"""
Transcription Model - Audio/Video Transcription
CoachConnect v6.0.0
"""

from app import db
from datetime import datetime


class Transcription(db.Model):
    """Audio/Video Transcriptions"""
    
    __tablename__ = 'transcriptions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    session_id = db.Column(db.Integer, nullable=False, index=True)
    video_id = db.Column(db.Integer, db.ForeignKey('video_recordings.id'))
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Transcription content
    text = db.Column(db.Text, nullable=False)
    language = db.Column(db.String(10), default='en')
    
    # Timestamps and segments
    segments = db.Column(db.JSON)  # Array of {start, end, text, speaker}
    
    # Processing info
    model_used = db.Column(db.String(50), default='whisper')  # e.g., 'whisper', 'deepgram'
    processing_time = db.Column(db.Float)  # Seconds
    confidence_score = db.Column(db.Float)  # 0-1
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('transcriptions', lazy='dynamic'))
    video = db.relationship('VideoRecording', backref=db.backref('transcription', uselist=False))
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'video_id': self.video_id,
            'text': self.text,
            'language': self.language,
            'segments': self.segments,
            'confidence_score': self.confidence_score,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
