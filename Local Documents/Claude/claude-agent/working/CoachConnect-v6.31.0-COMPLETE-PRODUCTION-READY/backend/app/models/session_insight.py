"""
AI Session Insights - v6.7.0
Auto-generate session summaries, action items, and progress reports
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON
import logging

logger = logging.getLogger(__name__)


class SessionInsight(db.Model):
    """AI-generated insights for coaching sessions"""
    __tablename__ = 'session_insights'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False, unique=True)
    
    # AI-Generated Content
    summary = db.Column(db.Text)  # Session summary
    key_points = db.Column(JSON)  # List of key discussion points
    action_items = db.Column(JSON)  # List of action items with deadlines
    progress_notes = db.Column(db.Text)  # Progress compared to previous sessions
    next_steps = db.Column(JSON)  # Recommended next steps
    
    # Session Metadata
    duration_minutes = db.Column(db.Integer)
    topics_discussed = db.Column(JSON)  # Array of topics
    sentiment_score = db.Column(db.Float)  # -1 to 1 (negative to positive)
    engagement_score = db.Column(db.Float)  # 0 to 1
    
    # Transcription (if available)
    transcript = db.Column(db.Text)
    transcript_confidence = db.Column(db.Float)  # 0 to 1
    keywords = db.Column(JSON)  # Extracted keywords
    
    # Status
    is_generated = db.Column(db.Boolean, default=False)
    generation_method = db.Column(db.String(50))  # 'ai', 'manual', 'hybrid'
    reviewed_by_coach = db.Column(db.Boolean, default=False)
    shared_with_client = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    booking = db.relationship('Booking', backref=db.backref('insight', uselist=False))
    
    def to_dict(self, include_transcript=False):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'summary': self.summary,
            'key_points': self.key_points,
            'action_items': self.action_items,
            'progress_notes': self.progress_notes,
            'next_steps': self.next_steps,
            'metadata': {
                'duration_minutes': self.duration_minutes,
                'topics_discussed': self.topics_discussed,
                'sentiment_score': self.sentiment_score,
                'engagement_score': self.engagement_score
            },
            'transcript': self.transcript if include_transcript else None,
            'transcript_confidence': self.transcript_confidence,
            'keywords': self.keywords,
            'status': {
                'is_generated': self.is_generated,
                'generation_method': self.generation_method,
                'reviewed_by_coach': self.reviewed_by_coach,
                'shared_with_client': self.shared_with_client
            },
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class SessionInsightGenerator:
    """Generate AI-powered session insights"""
    
    @staticmethod
    def generate_insight(booking_id: int, transcript: str = None) -> SessionInsight:
        """
        Generate AI insights for a session
        
        Args:
            booking_id: Booking ID
            transcript: Optional session transcript
            
        Returns:
            SessionInsight instance
        """
        from app.models.marketplace_models import Booking
        
        booking = Booking.query.get(booking_id)
        if not booking:
            logger.error(f"Booking {booking_id} not found")
            return None
        
        # Check if insight already exists
        existing = SessionInsight.query.filter_by(booking_id=booking_id).first()
        if existing:
            return existing
        
        # Create new insight
        insight = SessionInsight(booking_id=booking_id)
        
        # If transcript provided, analyze it
        if transcript:
            insight.transcript = transcript
            insight.transcript_confidence = 0.95  # Placeholder
            insight = SessionInsightGenerator._analyze_transcript(insight, transcript)
        else:
            # Generate generic insight based on booking metadata
            insight = SessionInsightGenerator._generate_generic_insight(insight, booking)
        
        insight.is_generated = True
        insight.generation_method = 'ai' if transcript else 'template'
        
        db.session.add(insight)
        db.session.commit()
        
        return insight
    
    @staticmethod
    def _analyze_transcript(insight: SessionInsight, transcript: str) -> SessionInsight:
        """Analyze transcript to extract insights"""
        
        # This is a simplified version - in production, would use LLM API
        # For now, using rule-based extraction
        
        lines = transcript.split('\n')
        word_count = len(transcript.split())
        
        # Extract duration from word count (rough estimate: 150 words/min)
        insight.duration_minutes = max(int(word_count / 150), 30)
        
        # Generate summary
        insight.summary = SessionInsightGenerator._generate_summary(transcript)
        
        # Extract key points
        insight.key_points = SessionInsightGenerator._extract_key_points(transcript)
        
        # Extract action items
        insight.action_items = SessionInsightGenerator._extract_action_items(transcript)
        
        # Extract keywords
        insight.keywords = SessionInsightGenerator._extract_keywords(transcript)
        
        # Sentiment analysis
        insight.sentiment_score = SessionInsightGenerator._analyze_sentiment(transcript)
        
        # Engagement score
        insight.engagement_score = SessionInsightGenerator._calculate_engagement(transcript)
        
        # Topics
        insight.topics_discussed = SessionInsightGenerator._extract_topics(transcript)
        
        # Progress notes
        insight.progress_notes = SessionInsightGenerator._generate_progress_notes(insight.booking_id)
        
        # Next steps
        insight.next_steps = SessionInsightGenerator._recommend_next_steps(
            insight.action_items, insight.topics_discussed
        )
        
        return insight
    
    @staticmethod
    def _generate_generic_insight(insight: SessionInsight, booking) -> SessionInsight:
        """Generate generic insight without transcript"""
        
        insight.duration_minutes = booking.duration or 60
        
        insight.summary = (
            f"Session completed successfully. The coach worked with the client on their "
            f"{booking.coach.specialties[0] if booking.coach.specialties else 'goals'}. "
            f"Duration: {booking.duration or 60} minutes."
        )
        
        insight.key_points = [
            f"Discussed {booking.coach.specialties[0] if booking.coach.specialties else 'coaching goals'}",
            "Reviewed current progress",
            "Set objectives for next session"
        ]
        
        insight.action_items = [
            {
                'task': 'Practice techniques discussed in session',
                'deadline': '7 days',
                'status': 'pending'
            },
            {
                'task': 'Prepare questions for next session',
                'deadline': 'before next session',
                'status': 'pending'
            }
        ]
        
        insight.sentiment_score = 0.7  # Positive default
        insight.engagement_score = 0.8  # Good default
        insight.topics_discussed = booking.coach.specialties or ['general coaching']
        insight.keywords = ['coaching', 'progress', 'goals']
        
        insight.progress_notes = "Session completed as scheduled. Client engaged and receptive."
        
        insight.next_steps = [
            "Schedule follow-up session",
            "Review action items before next meeting",
            "Continue practicing discussed techniques"
        ]
        
        return insight
    
    @staticmethod
    def _generate_summary(transcript: str) -> str:
        """Generate session summary from transcript"""
        # Simplified - production would use LLM summarization
        
        sentences = transcript.split('. ')
        if len(sentences) < 5:
            return transcript[:200] + "..." if len(transcript) > 200 else transcript
        
        # Take first and last few sentences
        summary_parts = sentences[:2] + sentences[-2:]
        summary = '. '.join(summary_parts) + '.'
        
        return summary[:500]
    
    @staticmethod
    def _extract_key_points(transcript: str) -> list:
        """Extract key discussion points"""
        # Simplified keyword extraction
        
        key_point_indicators = [
            'important', 'key', 'main', 'primary', 'focus',
            'goal', 'objective', 'challenge', 'issue', 'problem'
        ]
        
        sentences = transcript.split('. ')
        key_points = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(indicator in sentence_lower for indicator in key_point_indicators):
                if len(sentence) > 20 and len(sentence) < 150:
                    key_points.append(sentence.strip())
        
        return key_points[:5]  # Top 5 key points
    
    @staticmethod
    def _extract_action_items(transcript: str) -> list:
        """Extract action items and tasks"""
        # Look for action-oriented language
        
        action_indicators = [
            'will', 'should', 'need to', 'going to', 'plan to',
            'homework', 'assignment', 'practice', 'work on', 'try to'
        ]
        
        sentences = transcript.split('. ')
        action_items = []
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(indicator in sentence_lower for indicator in action_indicators):
                action_items.append({
                    'task': sentence.strip(),
                    'deadline': 'before next session',
                    'status': 'pending',
                    'extracted_from': 'transcript'
                })
        
        return action_items[:7]  # Up to 7 action items
    
    @staticmethod
    def _extract_keywords(transcript: str) -> list:
        """Extract important keywords"""
        # Simple frequency-based extraction
        
        from collections import Counter
        import re
        
        # Remove common words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
            'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'i', 'you', 'he', 'she', 'it', 'we', 'they'
        }
        
        # Extract words
        words = re.findall(r'\b[a-z]{4,}\b', transcript.lower())
        
        # Filter and count
        filtered_words = [w for w in words if w not in stop_words]
        word_counts = Counter(filtered_words)
        
        # Get top keywords
        keywords = [word for word, count in word_counts.most_common(10)]
        
        return keywords
    
    @staticmethod
    def _analyze_sentiment(transcript: str) -> float:
        """Analyze sentiment of transcript (-1 to 1)"""
        # Simplified sentiment analysis
        
        positive_words = [
            'great', 'excellent', 'good', 'happy', 'pleased', 'progress',
            'improvement', 'better', 'success', 'achieved', 'accomplished'
        ]
        
        negative_words = [
            'difficult', 'hard', 'struggle', 'problem', 'issue', 'frustrated',
            'disappointed', 'confused', 'stuck', 'worried', 'concerned'
        ]
        
        transcript_lower = transcript.lower()
        
        positive_count = sum(transcript_lower.count(word) for word in positive_words)
        negative_count = sum(transcript_lower.count(word) for word in negative_words)
        
        total = positive_count + negative_count
        if total == 0:
            return 0.0
        
        sentiment = (positive_count - negative_count) / total
        return max(min(sentiment, 1.0), -1.0)
    
    @staticmethod
    def _calculate_engagement(transcript: str) -> float:
        """Calculate engagement score (0 to 1)"""
        # Based on participation indicators
        
        engagement_indicators = [
            '?',  # Questions indicate engagement
            '!',  # Enthusiasm
            'yes', 'yeah', 'exactly', 'right',  # Agreement
            'understand', 'see', 'got it'  # Comprehension
        ]
        
        transcript_lower = transcript.lower()
        
        indicator_count = sum(
            transcript_lower.count(indicator) for indicator in engagement_indicators
        )
        
        # Normalize by length
        words = len(transcript.split())
        if words == 0:
            return 0.5
        
        engagement = min(indicator_count / (words / 100), 1.0)  # Per 100 words
        return max(engagement, 0.3)  # Minimum baseline
    
    @staticmethod
    def _extract_topics(transcript: str) -> list:
        """Extract main topics discussed"""
        # Simplified topic extraction
        
        keywords = SessionInsightGenerator._extract_keywords(transcript)
        
        # Group related keywords into topics
        # This is very simplified - production would use topic modeling
        topics = []
        
        # Categorize keywords
        if any(word in keywords for word in ['goal', 'objective', 'target']):
            topics.append('Goal Setting')
        if any(word in keywords for word in ['challenge', 'problem', 'issue']):
            topics.append('Problem Solving')
        if any(word in keywords for word in ['practice', 'exercise', 'technique']):
            topics.append('Skill Development')
        if any(word in keywords for word in ['progress', 'improvement', 'growth']):
            topics.append('Progress Review')
        
        return topics if topics else ['General Discussion']
    
    @staticmethod
    def _generate_progress_notes(booking_id: int) -> str:
        """Generate progress notes compared to previous sessions"""
        from app.models.marketplace_models import Booking
        
        booking = Booking.query.get(booking_id)
        if not booking:
            return "First session - baseline established."
        
        # Get previous sessions
        previous_sessions = Booking.query.filter(
            Booking.coach_id == booking.coach_id,
            Booking.client_id == booking.client_id,
            Booking.id < booking_id,
            Booking.status == 'completed'
        ).order_by(Booking.created_at.desc()).limit(3).all()
        
        if not previous_sessions:
            return "First session with this coach. Initial assessment completed."
        
        session_count = len(previous_sessions) + 1
        
        return (
            f"Session #{session_count} completed. Client shows continued engagement. "
            f"Building on progress from previous {len(previous_sessions)} session(s)."
        )
    
    @staticmethod
    def _recommend_next_steps(action_items: list, topics: list) -> list:
        """Recommend next steps based on session content"""
        next_steps = []
        
        # Always recommend scheduling follow-up
        next_steps.append("Schedule next session to maintain momentum")
        
        # Based on action items
        if action_items and len(action_items) > 0:
            next_steps.append(f"Complete {len(action_items)} action item(s) before next session")
        
        # Based on topics
        if topics:
            next_steps.append(f"Continue focus on {topics[0] if topics else 'discussed topics'}")
        
        # Generic recommendations
        next_steps.append("Practice techniques discussed")
        next_steps.append("Track progress and note questions for next session")
        
        return next_steps[:5]
