"""
Quiz & Assessment Models - v6.18.0
Quizzes, questions, answers, and assessment tracking
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Quiz(db.Model):
    """Quizzes and assessments"""
    __tablename__ = 'quizzes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Quiz Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    quiz_type = db.Column(db.String(50), default='graded')
    # graded, practice, survey, assessment
    
    # Settings
    passing_score_percentage = db.Column(db.Float, default=70)
    time_limit_minutes = db.Column(db.Integer)  # NULL = no time limit
    
    # Attempts
    max_attempts = db.Column(db.Integer)  # NULL = unlimited
    allow_review_after_completion = db.Column(db.Boolean, default=True)
    show_correct_answers = db.Column(db.Boolean, default=True)
    
    # Randomization
    randomize_questions = db.Column(db.Boolean, default=False)
    randomize_answers = db.Column(db.Boolean, default=True)
    
    # Questions
    total_questions = db.Column(db.Integer, default=0)
    total_points = db.Column(db.Float, default=0)
    
    # Status
    is_published = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='quizzes')
    coach = db.relationship('User', backref='quizzes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'quiz_type': self.quiz_type,
            'settings': {
                'passing_score': self.passing_score_percentage,
                'time_limit_minutes': self.time_limit_minutes,
                'max_attempts': self.max_attempts,
                'allow_review': self.allow_review_after_completion,
                'show_correct_answers': self.show_correct_answers
            },
            'randomization': {
                'questions': self.randomize_questions,
                'answers': self.randomize_answers
            },
            'stats': {
                'total_questions': self.total_questions,
                'total_points': self.total_points
            },
            'is_published': self.is_published
        }


class QuizQuestion(db.Model):
    """Quiz questions"""
    __tablename__ = 'quiz_questions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    quiz_id = db.Column(db.Integer, db.ForeignKey('quizzes.id'), nullable=False)
    
    # Question
    question_text = db.Column(db.Text, nullable=False)
    question_type = db.Column(db.String(50), nullable=False)
    # multiple_choice, true_false, short_answer, essay, fill_blank, matching
    
    # Media
    image_url = db.Column(db.String(500))
    video_url = db.Column(db.String(500))
    
    # Points
    points = db.Column(db.Float, default=1)
    
    # Order
    display_order = db.Column(db.Integer, nullable=False)
    
    # Explanation
    explanation = db.Column(db.Text)  # Shown after answer
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    quiz = db.relationship('Quiz', backref='questions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'quiz_id': self.quiz_id,
            'question_text': self.question_text,
            'question_type': self.question_type,
            'media': {
                'image': self.image_url,
                'video': self.video_url
            },
            'points': self.points,
            'display_order': self.display_order,
            'explanation': self.explanation
        }


class QuizAnswer(db.Model):
    """Answer choices for quiz questions"""
    __tablename__ = 'quiz_answers'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    question_id = db.Column(db.Integer, db.ForeignKey('quiz_questions.id'), nullable=False)
    
    # Answer
    answer_text = db.Column(db.Text, nullable=False)
    
    # Correctness
    is_correct = db.Column(db.Boolean, default=False)
    
    # Order
    display_order = db.Column(db.Integer, nullable=False)
    
    # For Matching Questions
    match_pair_id = db.Column(db.Integer)  # Links matching pairs
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    question = db.relationship('QuizQuestion', backref='answers')
    
    def to_dict(self):
        return {
            'id': self.id,
            'question_id': self.question_id,
            'answer_text': self.answer_text,
            'is_correct': self.is_correct,
            'display_order': self.display_order
        }


class QuizAttempt(db.Model):
    """Student quiz attempts"""
    __tablename__ = 'quiz_attempts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    quiz_id = db.Column(db.Integer, db.ForeignKey('quizzes.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    
    # Attempt Info
    attempt_number = db.Column(db.Integer, nullable=False)
    
    # Scoring
    score_points = db.Column(db.Float, default=0)
    score_percentage = db.Column(db.Float, default=0)
    total_possible_points = db.Column(db.Float)
    
    # Status
    status = db.Column(db.String(50), default='in_progress')
    # in_progress, submitted, graded
    
    # Pass/Fail
    passed = db.Column(db.Boolean, default=False)
    
    # Answers
    answers_json = db.Column(db.JSON, default={})
    # {question_id: selected_answer_id or text}
    
    # Time Tracking
    time_spent_seconds = db.Column(db.Integer, default=0)
    time_limit_seconds = db.Column(db.Integer)
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    submitted_at = db.Column(db.DateTime)
    graded_at = db.Column(db.DateTime)
    
    # Relationships
    quiz = db.relationship('Quiz', backref='attempts')
    student = db.relationship('User', backref='quiz_attempts')
    enrollment = db.relationship('CourseEnrollment', backref='quiz_attempts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'quiz_id': self.quiz_id,
            'student_id': self.student_id,
            'attempt_number': self.attempt_number,
            'score': {
                'points': self.score_points,
                'percentage': self.score_percentage,
                'total_possible': self.total_possible_points
            },
            'status': self.status,
            'passed': self.passed,
            'time': {
                'spent_seconds': self.time_spent_seconds,
                'limit_seconds': self.time_limit_seconds
            },
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None
        }


class Certificate(db.Model):
    """Course completion certificates"""
    __tablename__ = 'certificates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    
    # Certificate Info
    certificate_number = db.Column(db.String(100), unique=True, nullable=False, index=True)
    
    # Student Info (snapshot at time of issue)
    student_name = db.Column(db.String(255), nullable=False)
    student_email = db.Column(db.String(255))
    
    # Course Info (snapshot)
    course_title = db.Column(db.String(500), nullable=False)
    coach_name = db.Column(db.String(255))
    
    # Completion Details
    completion_date = db.Column(db.Date, nullable=False)
    total_hours = db.Column(db.Float)
    final_score_percentage = db.Column(db.Float)
    
    # Certificate Template
    template_id = db.Column(db.Integer)
    
    # Files
    certificate_url = db.Column(db.String(500))  # PDF download link
    thumbnail_url = db.Column(db.String(500))
    
    # Verification
    verification_code = db.Column(db.String(100), unique=True, nullable=False)
    is_revoked = db.Column(db.Boolean, default=False)
    revoked_at = db.Column(db.DateTime)
    revocation_reason = db.Column(db.Text)
    
    # Sharing
    is_public = db.Column(db.Boolean, default=True)
    share_on_linkedin = db.Column(db.Boolean, default=False)
    
    # Timestamps
    issued_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='certificates')
    student = db.relationship('User', backref='certificates')
    enrollment = db.relationship('CourseEnrollment', backref='certificate')
    
    def to_dict(self):
        return {
            'id': self.id,
            'certificate_number': self.certificate_number,
            'student': {
                'name': self.student_name,
                'email': self.student_email
            },
            'course': {
                'title': self.course_title,
                'coach': self.coach_name
            },
            'completion': {
                'date': self.completion_date.isoformat() if self.completion_date else None,
                'total_hours': self.total_hours,
                'final_score': self.final_score_percentage
            },
            'files': {
                'certificate_url': self.certificate_url,
                'thumbnail_url': self.thumbnail_url
            },
            'verification': {
                'code': self.verification_code,
                'is_revoked': self.is_revoked
            },
            'is_public': self.is_public,
            'issued_at': self.issued_at.isoformat() if self.issued_at else None
        }


class Assignment(db.Model):
    """Course assignments"""
    __tablename__ = 'assignments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Assignment Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text, nullable=False)
    instructions = db.Column(db.Text)
    
    # Requirements
    submission_type = db.Column(db.String(50), nullable=False)
    # text, file_upload, video_upload, url
    
    max_file_size_mb = db.Column(db.Integer, default=10)
    allowed_file_types = db.Column(db.JSON, default=[])  # ["pdf", "docx", "mp4"]
    
    # Grading
    total_points = db.Column(db.Float, default=100)
    is_graded = db.Column(db.Boolean, default=True)
    
    # Due Date
    has_due_date = db.Column(db.Boolean, default=False)
    due_date = db.Column(db.DateTime)
    allow_late_submission = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    lesson = db.relationship('Lesson', backref='assignments')
    course = db.relationship('Course', backref='assignments')
    
    def to_dict(self):
        return {
            'id': self.id,
            'lesson_id': self.lesson_id,
            'course_id': self.course_id,
            'title': self.title,
            'description': self.description,
            'instructions': self.instructions,
            'submission': {
                'type': self.submission_type,
                'max_file_size_mb': self.max_file_size_mb,
                'allowed_types': self.allowed_file_types
            },
            'grading': {
                'is_graded': self.is_graded,
                'total_points': self.total_points
            },
            'due_date': {
                'has_due_date': self.has_due_date,
                'due_date': self.due_date.isoformat() if self.due_date else None,
                'allow_late': self.allow_late_submission
            }
        }


class AssignmentSubmission(db.Model):
    """Student assignment submissions"""
    __tablename__ = 'assignment_submissions'
    
    id = db.Column(db.Integer, primary_key=True)
    assignment_id = db.Column(db.Integer, db.ForeignKey('assignments.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    
    # Submission
    submission_text = db.Column(db.Text)
    submission_url = db.Column(db.String(500))
    file_urls = db.Column(db.JSON, default=[])
    
    # Status
    status = db.Column(db.String(50), default='submitted')
    # submitted, grading, graded, returned
    
    # Grading
    score_points = db.Column(db.Float)
    score_percentage = db.Column(db.Float)
    feedback = db.Column(db.Text)
    
    graded_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    graded_at = db.Column(db.DateTime)
    
    # Late Submission
    is_late = db.Column(db.Boolean, default=False)
    
    # Timestamps
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    assignment = db.relationship('Assignment', backref='submissions')
    student = db.relationship('User', foreign_keys=[student_id], backref='assignment_submissions')
    graded_by = db.relationship('User', foreign_keys=[graded_by_id], backref='graded_assignments')
    enrollment = db.relationship('CourseEnrollment', backref='assignment_submissions')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('assignment_id', 'student_id', name='uq_assignment_student'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'assignment_id': self.assignment_id,
            'student_id': self.student_id,
            'submission': {
                'text': self.submission_text,
                'url': self.submission_url,
                'files': self.file_urls
            },
            'status': self.status,
            'grading': {
                'score_points': self.score_points,
                'score_percentage': self.score_percentage,
                'feedback': self.feedback,
                'graded_by_id': self.graded_by_id,
                'graded_at': self.graded_at.isoformat() if self.graded_at else None
            },
            'is_late': self.is_late,
            'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None
        }
