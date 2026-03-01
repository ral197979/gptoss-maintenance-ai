"""
File Sharing API Routes - v6.8.0
Secure file exchange with versioning and access control
"""

from flask import Blueprint, request, jsonify, current_app, send_file
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
import os

from app.models.marketplace_models import db, User
from app.models.file_sharing_models import SharedFile, FileFolder, FileComment
from app.services.file_share_service import FileShareService

files_bp = Blueprint('files', __name__, url_prefix='/api/v1/files')

UPLOAD_FOLDER = '/tmp/file_uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@files_bp.route('/upload', methods=['POST'])
@jwt_required()
def upload_file():
    """
    Upload a new file
    
    Form Data:
        file: File to upload (required)
        title: File title (optional)
        description: Description (optional)
        folder_id: Folder ID (optional)
        booking_id: Booking ID (optional)
        tags: Comma-separated tags (optional)
    """
    try:
        current_user_id = get_jwt_identity()
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get metadata
        title = request.form.get('title')
        description = request.form.get('description')
        folder_id = request.form.get('folder_id', type=int)
        booking_id = request.form.get('booking_id', type=int)
        tags_str = request.form.get('tags', '')
        tags = [t.strip() for t in tags_str.split(',') if t.strip()] if tags_str else []
        
        # Upload file
        shared_file = FileShareService.upload_file(
            file=file,
            owner_id=current_user_id,
            title=title,
            description=description,
            folder_id=folder_id,
            booking_id=booking_id,
            tags=tags
        )
        
        return jsonify({
            'success': True,
            'data': shared_file.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error uploading file: {str(e)}")
        return jsonify({'error': 'Failed to upload file'}), 500


@files_bp.route('/<int:file_id>', methods=['GET'])
@jwt_required()
def get_file(file_id):
    """Get file metadata"""
    try:
        current_user_id = get_jwt_identity()
        
        file = SharedFile.query.get(file_id)
        if not file or file.is_deleted:
            return jsonify({'error': 'File not found'}), 404
        
        # Check access
        if not FileShareService.check_access(file_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        # Increment view count
        file.view_count += 1
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': file.to_dict(include_path=True)
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting file: {str(e)}")
        return jsonify({'error': 'Failed to get file'}), 500


@files_bp.route('/<int:file_id>/download', methods=['GET'])
@jwt_required()
def download_file(file_id):
    """Download file"""
    try:
        current_user_id = get_jwt_identity()
        
        file = SharedFile.query.get(file_id)
        if not file or file.is_deleted:
            return jsonify({'error': 'File not found'}), 404
        
        # Check access
        if not FileShareService.check_access(file_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        # Track download
        FileShareService.track_download(
            file_id=file_id,
            user_id=current_user_id,
            ip_address=request.remote_addr,
            user_agent=request.headers.get('User-Agent')
        )
        
        # In production, would serve from S3/cloud storage
        # For now, return success
        return jsonify({
            'success': True,
            'message': 'Download tracked',
            'download_url': f'/storage/download/{file.share_token}'
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error downloading file: {str(e)}")
        return jsonify({'error': 'Failed to download file'}), 500


@files_bp.route('/<int:file_id>/version', methods=['POST'])
@jwt_required()
def upload_new_version(file_id):
    """Upload new version of existing file"""
    try:
        current_user_id = get_jwt_identity()
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        new_version = FileShareService.create_new_version(
            file=file,
            original_file_id=file_id,
            user_id=current_user_id
        )
        
        return jsonify({
            'success': True,
            'message': 'New version uploaded',
            'data': new_version.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error uploading version: {str(e)}")
        return jsonify({'error': 'Failed to upload version'}), 500


@files_bp.route('/<int:file_id>/versions', methods=['GET'])
@jwt_required()
def get_version_history(file_id):
    """Get all versions of a file"""
    try:
        current_user_id = get_jwt_identity()
        
        # Check access to current file
        if not FileShareService.check_access(file_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        versions = FileShareService.get_version_history(file_id)
        
        return jsonify({
            'success': True,
            'data': {
                'versions': versions,
                'count': len(versions)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting version history: {str(e)}")
        return jsonify({'error': 'Failed to get version history'}), 500


@files_bp.route('/<int:file_id>/share', methods=['POST'])
@jwt_required()
def share_file(file_id):
    """
    Share file with users
    
    Body:
        {
            "user_ids": [123, 456],
            "expires_hours": 48
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        file = SharedFile.query.get(file_id)
        if not file or file.owner_id != current_user_id:
            return jsonify({'error': 'File not found or access denied'}), 403
        
        user_ids = data.get('user_ids', [])
        expires_hours = data.get('expires_hours')
        
        success = FileShareService.share_file(
            file_id=file_id,
            shared_with_ids=user_ids,
            expires_hours=expires_hours
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': f'File shared with {len(user_ids)} user(s)'
            }), 200
        else:
            return jsonify({'error': 'Failed to share file'}), 500
        
    except Exception as e:
        current_app.logger.error(f"Error sharing file: {str(e)}")
        return jsonify({'error': 'Failed to share file'}), 500


@files_bp.route('/<int:file_id>', methods=['DELETE'])
@jwt_required()
def delete_file(file_id):
    """Delete file"""
    try:
        current_user_id = get_jwt_identity()
        
        success = FileShareService.delete_file(file_id, current_user_id)
        
        if success:
            return jsonify({
                'success': True,
                'message': 'File deleted'
            }), 200
        else:
            return jsonify({'error': 'Failed to delete file'}), 400
        
    except Exception as e:
        current_app.logger.error(f"Error deleting file: {str(e)}")
        return jsonify({'error': 'Failed to delete file'}), 500


@files_bp.route('/list', methods=['GET'])
@jwt_required()
def list_files():
    """List user's files"""
    try:
        current_user_id = get_jwt_identity()
        
        folder_id = request.args.get('folder_id', type=int)
        booking_id = request.args.get('booking_id', type=int)
        
        query = SharedFile.query.filter(
            SharedFile.is_deleted == False
        ).filter(
            db.or_(
                SharedFile.owner_id == current_user_id,
                SharedFile.shared_with.contains([current_user_id])
            )
        )
        
        if folder_id:
            query = query.filter_by(folder_id=folder_id)
        
        if booking_id:
            query = query.filter_by(booking_id=booking_id)
        
        files = query.order_by(SharedFile.uploaded_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [f.to_dict() for f in files]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error listing files: {str(e)}")
        return jsonify({'error': 'Failed to list files'}), 500


# Folder endpoints

@folders_bp = Blueprint('folders', __name__, url_prefix='/api/v1/folders')

@folders_bp.route('/create', methods=['POST'])
@jwt_required()
def create_folder():
    """
    Create a new folder
    
    Body:
        {
            "name": "Session Materials",
            "parent_folder_id": 123,
            "description": "Optional description"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        folder = FileShareService.create_folder(
            owner_id=current_user_id,
            name=data.get('name'),
            parent_folder_id=data.get('parent_folder_id'),
            description=data.get('description')
        )
        
        return jsonify({
            'success': True,
            'data': folder.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating folder: {str(e)}")
        return jsonify({'error': 'Failed to create folder'}), 500


@folders_bp.route('/list', methods=['GET'])
@jwt_required()
def list_folders():
    """List user's folders"""
    try:
        current_user_id = get_jwt_identity()
        
        folders = FileFolder.query.filter_by(owner_id=current_user_id).all()
        
        return jsonify({
            'success': True,
            'data': [f.to_dict() for f in folders]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error listing folders: {str(e)}")
        return jsonify({'error': 'Failed to list folders'}), 500


# Comment endpoints

@files_bp.route('/<int:file_id>/comments', methods=['GET'])
@jwt_required()
def get_comments(file_id):
    """Get comments for a file"""
    try:
        current_user_id = get_jwt_identity()
        
        # Check access
        if not FileShareService.check_access(file_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        comments = FileComment.query.filter_by(
            file_id=file_id,
            is_deleted=False,
            parent_comment_id=None  # Top-level comments only
        ).order_by(FileComment.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [c.to_dict() for c in comments]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting comments: {str(e)}")
        return jsonify({'error': 'Failed to get comments'}), 500


@files_bp.route('/<int:file_id>/comments', methods=['POST'])
@jwt_required()
def add_comment(file_id):
    """
    Add comment to file
    
    Body:
        {
            "comment": "Great resource!",
            "parent_comment_id": 123
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        # Check access
        if not FileShareService.check_access(file_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        comment = FileShareService.add_comment(
            file_id=file_id,
            user_id=current_user_id,
            comment=data.get('comment'),
            parent_comment_id=data.get('parent_comment_id')
        )
        
        return jsonify({
            'success': True,
            'data': comment.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error adding comment: {str(e)}")
        return jsonify({'error': 'Failed to add comment'}), 500
