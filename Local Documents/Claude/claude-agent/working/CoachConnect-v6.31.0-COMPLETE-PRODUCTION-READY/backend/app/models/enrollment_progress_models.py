"""
Enrollment & Progress Models - v6.18.0
Course enrollments, student progress, and completion tracking
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class CourseEnrollment(db.Model):
    """Student course enrollments"""
    __tablename__ = 'course_enrollments'
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Enrollment Type
    enrollment_type = db.Column(db.String(50), default='paid')
    # paid, free, gifted, scholarship, trial
    
    # Payment
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    amount_paid = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    
    # Access
    access_granted_at = db.Column(db.DateTime, default=datetime.utcnow)
    access_expires_at = db.Column(db.DateTime)  # NULL for lifetime access
    
    # Status
    status = db.Column(db.String(50), default='active')
    # active, completed, expired, suspended, refunded
    
    # Progress
    progress_percentage = db.Column(db.Float, default=0)
    lessons_completed = db.Column(db.Integer, default=0)
    lessons_total = db.Column(db.Integer)
    
    # Time Tracking
    total_watch_time_minutes = db.Column(db.Integer, default=0)
    last_accessed_at = db.Column(db.DateTime)
    
    # Completion
    completed_at = db.Column(db.DateTime)
    completion_percentage_required = db.Column(db.Float, default=100)
    
    # Certificate
    certificate_issued = db.Column(db.Boolean, default=False)
    certificate_issued_at = db.Column(db.DateTime)
    certificate_id = db.Column(db.Integer, db.ForeignKey('certificates.id'))
    
    # Drip Schedule
    next_lesson_unlock_at = db.Column(db.DateTime)
    
    # Rating/Review
    has_reviewed = db.Column(db.Boolean, default=False)
    rating = db.Column(db.Integer)  # 1-5
    
    # Notifications
    reminder_emails_enabled = db.Column(db.Boolean, default=True)
    
    # Timestamps
    enrolled_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    course = db.relationship('Course', backref='enrollments')
    student = db.relationship('User', backref='course_enrollments')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('course_id', 'student_id', name='uq_course_student'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'student_id': self.student_id,
            'enrollment_type': self.enrollment_type,
            'payment': {
                'amount': self.amount_paid,
                'currency': self.currency
            },
            'access': {
                'granted_at': self.access_granted_at.isoformat() if self.access_granted_at else None,
                'expires_at': self.access_expires_at.isoformat() if self.access_expires_at else None
            },
            'status': self.status,
            'progress': {
                'percentage': self.progress_percentage,
                'lessons_completed': self.lessons_completed,
                'lessons_total': self.lessons_total
            },
            'time': {
                'total_watch_minutes': self.total_watch_time_minutes,
                'last_accessed': self.last_accessed_at.isoformat() if self.last_accessed_at else None
            },
            'completion': {
                'completed': self.completed_at is not None,
                'completed_at': self.completed_at.isoformat() if self.completed_at else None,
                'certificate_issued': self.certificate_issued
            },
            'rating': self.rating,
            'enrolled_at': self.enrolled_at.isoformat() if self.enrolled_at else None
        }


class LessonProgress(db.Model):
    """Individual lesson progress tracking"""
    __tablename__ = 'lesson_progress'
    
    id = db.Column(db.Integer, primary_key=True)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Progress
    status = db.Column(db.String(50), default='not_started')
    # not_started, in_progress, completed
    
    progress_percentage = db.Column(db.Float, default=0)
    
    # Video Progress
    last_video_position_seconds = db.Column(db.Integer, default=0)
    video_watched_percentage = db.Column(db.Float, default=0)
    video_completed = db.Column(db.Boolean, default=False)
    
    # Article Progress
    article_read = db.Column(db.Boolean, default=False)
    article_read_time_seconds = db.Column(db.Integer, default=0)
    
    # Quiz Progress
    quiz_attempted = db.Column(db.Boolean, default=False)
    quiz_passed = db.Column(db.Boolean, default=False)
    quiz_score = db.Column(db.Float)
    quiz_attempts = db.Column(db.Integer, default=0)
    
    # Completion
    completed = db.Column(db.Boolean, default=False)
    completed_at = db.Column(db.DateTime)
    
    # Notes
    student_notes = db.Column(db.Text)
    
    # Timestamps
    started_at = db.Column(db.DateTime)
    last_accessed_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    enrollment = db.relationship('CourseEnrollment', backref='lesson_progress')
    lesson = db.relationship('Lesson', backref='student_progress')
    student = db.relationship('User', backref='lesson_progress')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('enrollment_id', 'lesson_id', name='uq_enrollment_lesson'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'enrollment_id': self.enrollment_id,
            'lesson_id': self.lesson_id,
            'student_id': self.student_id,
            'status': self.status,
            'progress_percentage': self.progress_percentage,
            'video': {
                'position_seconds': self.last_video_position_seconds,
                'watched_percentage': self.video_watched_percentage,
                'completed': self.video_completed
            },
            'quiz': {
                'attempted': self.quiz_attempted,
                'passed': self.quiz_passed,
                'score': self.quiz_score,
                'attempts': self.quiz_attempts
            },
            'completed': self.completed,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'last_accessed': self.last_accessed_at.isoformat() if self.last_accessed_at else None
        }


class StudentNote(db.Model):
    """Student notes on lessons"""
    __tablename__ = 'student_notes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Note Content
    note_text = db.Column(db.Text, nullable=False)
    
    # Video Timestamp (if applicable)
    video_timestamp_seconds = db.Column(db.Integer)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    student = db.relationship('User', backref='course_notes')
    lesson = db.relationship('Lesson', backref='student_notes')
    course = db.relationship('Course', backref='student_notes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'student_id': self.student_id,
            'lesson_id': self.lesson_id,
            'course_id': self.course_id,
            'note_text': self.note_text,
            'video_timestamp_seconds': self.video_timestamp_seconds,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class CourseReview(db.Model):
    """Student course reviews and ratings"""
    __tablename__ = 'course_reviews'
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    
    # Rating
    overall_rating = db.Column(db.Integer, nullable=False)  # 1-5
    
    # Detailed Ratings
    content_rating = db.Column(db.Integer)  # 1-5
    instructor_rating = db.Column(db.Integer)  # 1-5
    value_rating = db.Column(db.Integer)  # 1-5
    
    # Review
    review_title = db.Column(db.String(255))
    review_text = db.Column(db.Text)
    
    # Would Recommend
    would_recommend = db.Column(db.Boolean)
    
    # Verification
    is_verified_purchase = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(50), default='published')
    # pending, published, flagged, removed
    
    # Moderation
    flagged_count = db.Column(db.Integer, default=0)
    flag_reason = db.Column(db.String(255))
    
    # Helpful Votes
    helpful_count = db.Column(db.Integer, default=0)
    not_helpful_count = db.Column(db.Integer, default=0)
    
    # Instructor Response
    instructor_response = db.Column(db.Text)
    instructor_responded_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='reviews')
    student = db.relationship('User', backref='course_reviews')
    enrollment = db.relationship('CourseEnrollment', backref='review')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('course_id', 'student_id', name='uq_course_review'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'student_id': self.student_id,
            'rating': {
                'overall': self.overall_rating,
                'content': self.content_rating,
                'instructor': self.instructor_rating,
                'value': self.value_rating
            },
            'review': {
                'title': self.review_title,
                'text': self.review_text
            },
            'would_recommend': self.would_recommend,
            'is_verified': self.is_verified_purchase,
            'status': self.status,
            'helpful': {
                'helpful_count': self.helpful_count,
                'not_helpful_count': self.not_helpful_count
            },
            'instructor_response': {
                'response': self.instructor_response,
                'responded_at': self.instructor_responded_at.isoformat() if self.instructor_responded_at else None
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ReviewHelpfulness(db.Model):
    """Helpfulness votes on reviews"""
    __tablename__ = 'review_helpfulness'
    
    id = db.Column(db.Integer, primary_key=True)
    review_id = db.Column(db.Integer, db.ForeignKey('course_reviews.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Vote
    is_helpful = db.Column(db.Boolean, nullable=False)  # True = helpful, False = not helpful
    
    # Timestamp
    voted_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    review = db.relationship('CourseReview', backref='helpfulness_votes')
    user = db.relationship('User', backref='review_votes')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('review_id', 'user_id', name='uq_review_vote'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'review_id': self.review_id,
            'user_id': self.user_id,
            'is_helpful': self.is_helpful,
            'voted_at': self.voted_at.isoformat() if self.voted_at else None
        }
