"""
Quiz, Assessment & Certificate Models - v6.18.0
Quizzes, assessments, certificates, and student evaluations
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Quiz(db.Model):
    """Quizzes and assessments"""
    __tablename__ = 'quizzes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Quiz Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Settings
    quiz_type = db.Column(db.String(50), default='graded')  # graded, practice, survey
    
    # Passing
    passing_score = db.Column(db.Integer, default=70)  # Percentage
    max_attempts = db.Column(db.Integer)  # null = unlimited
    
    # Time Limit
    time_limit_minutes = db.Column(db.Integer)  # null = no limit
    
    # Questions
    total_questions = db.Column(db.Integer, default=0)
    total_points = db.Column(db.Integer, default=0)
    
    # Display
    show_correct_answers = db.Column(db.Boolean, default=True)
    show_score_immediately = db.Column(db.Boolean, default=True)
    randomize_questions = db.Column(db.Boolean, default=False)
    randomize_answers = db.Column(db.Boolean, default=False)
    
    # Requirements
    required_to_complete_course = db.Column(db.Boolean, default=False)
    
    # Stats
    total_attempts = db.Column(db.Integer, default=0)
    average_score = db.Column(db.Float)
    pass_rate = db.Column(db.Float)  # Percentage
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    lesson = db.relationship('Lesson', backref='lesson_quiz')
    course = db.relationship('Course', backref='course_quizzes')
    coach = db.relationship('User', backref='created_quizzes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'lesson_id': self.lesson_id,
            'course_id': self.course_id,
            'title': self.title,
            'description': self.description,
            'type': self.quiz_type,
            'settings': {
                'passing_score': self.passing_score,
                'max_attempts': self.max_attempts,
                'time_limit_minutes': self.time_limit_minutes
            },
            'structure': {
                'total_questions': self.total_questions,
                'total_points': self.total_points
            },
            'display': {
                'show_correct_answers': self.show_correct_answers,
                'show_score_immediately': self.show_score_immediately,
                'randomize_questions': self.randomize_questions,
                'randomize_answers': self.randomize_answers
            },
            'required': self.required_to_complete_course,
            'stats': {
                'attempts': self.total_attempts,
                'average_score': self.average_score,
                'pass_rate': self.pass_rate
            }
        }


class QuizQuestion(db.Model):
    """Questions in quizzes"""
    __tablename__ = 'quiz_questions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    quiz_id = db.Column(db.Integer, db.ForeignKey('quizzes.id'), nullable=False)
    
    # Question
    question_text = db.Column(db.Text, nullable=False)
    question_image_url = db.Column(db.String(500))
    
    # Type
    question_type = db.Column(db.String(50), nullable=False)
    # multiple_choice, true_false, short_answer, essay, matching, fill_in_blank
    
    # Order
    order_index = db.Column(db.Integer, nullable=False)
    
    # Points
    points = db.Column(db.Integer, default=1)
    
    # Answers (for multiple choice)
    answers = db.Column(db.JSON, default=[])
    # [
    #   {"text": "Option A", "is_correct": true, "explanation": "..."},
    #   {"text": "Option B", "is_correct": false, "explanation": "..."}
    # ]
    
    # Correct Answer (for other types)
    correct_answer = db.Column(db.Text)
    case_sensitive = db.Column(db.Boolean, default=False)
    
    # Explanation
    explanation = db.Column(db.Text)
    
    # Stats
    times_answered = db.Column(db.Integer, default=0)
    times_correct = db.Column(db.Integer, default=0)
    difficulty_score = db.Column(db.Float)  # 0-1, calculated from correctness rate
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    quiz = db.relationship('Quiz', backref='questions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'quiz_id': self.quiz_id,
            'question_text': self.question_text,
            'question_image_url': self.question_image_url,
            'question_type': self.question_type,
            'order_index': self.order_index,
            'points': self.points,
            'answers': self.answers,
            'explanation': self.explanation,
            'stats': {
                'answered': self.times_answered,
                'correct': self.times_correct,
                'difficulty': self.difficulty_score
            }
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
    attempt_number = db.Column(db.Integer, nullable=False)  # 1st, 2nd, 3rd attempt
    
    # Score
    score = db.Column(db.Float, nullable=False)  # Percentage 0-100
    points_earned = db.Column(db.Integer, default=0)
    points_possible = db.Column(db.Integer, nullable=False)
    
    # Result
    passed = db.Column(db.Boolean, default=False)
    
    # Answers
    answers = db.Column(db.JSON, default=[])
    # [
    #   {"question_id": 1, "answer": "Option A", "is_correct": true, "points": 1},
    #   {"question_id": 2, "answer": "Option C", "is_correct": false, "points": 0}
    # ]
    
    # Time
    time_spent_seconds = db.Column(db.Integer)
    
    # Status
    status = db.Column(db.String(50), default='completed')  # in_progress, completed, abandoned
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)
    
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
                'percentage': self.score,
                'points_earned': self.points_earned,
                'points_possible': self.points_possible
            },
            'passed': self.passed,
            'answers': self.answers,
            'time_spent': self.time_spent_seconds,
            'status': self.status,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None
        }


class Certificate(db.Model):
    """Course completion certificates"""
    __tablename__ = 'certificates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Certificate Info
    certificate_number = db.Column(db.String(100), unique=True, nullable=False, index=True)
    
    # Course & Student
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Details
    student_name = db.Column(db.String(255), nullable=False)
    course_title = db.Column(db.String(500), nullable=False)
    coach_name = db.Column(db.String(255), nullable=False)
    
    # Completion
    completion_date = db.Column(db.Date, nullable=False)
    grade = db.Column(db.String(50))  # A, B, C or Pass/Fail
    final_score = db.Column(db.Float)  # Percentage
    
    # Certificate Design
    template_id = db.Column(db.Integer)
    certificate_pdf_url = db.Column(db.String(500))
    certificate_image_url = db.Column(db.String(500))
    
    # Verification
    verification_code = db.Column(db.String(100), unique=True, nullable=False)
    is_verified = db.Column(db.Boolean, default=True)
    
    # Sharing
    is_public = db.Column(db.Boolean, default=True)
    share_url = db.Column(db.String(500))
    
    # Social Sharing
    shared_on_linkedin = db.Column(db.Boolean, default=False)
    shared_on_linkedin_at = db.Column(db.DateTime)
    
    # Views
    view_count = db.Column(db.Integer, default=0)
    
    # Revocation
    is_revoked = db.Column(db.Boolean, default=False)
    revoked_at = db.Column(db.DateTime)
    revocation_reason = db.Column(db.Text)
    
    # Timestamps
    issued_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='issued_certificates')
    student = db.relationship('User', foreign_keys=[student_id], backref='earned_certificates')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='issued_certificates')
    enrollment = db.relationship('CourseEnrollment', backref='certificate')
    
    def to_dict(self):
        return {
            'id': self.id,
            'certificate_number': self.certificate_number,
            'course': {
                'id': self.course_id,
                'title': self.course_title
            },
            'student': {
                'id': self.student_id,
                'name': self.student_name
            },
            'coach': {
                'id': self.coach_id,
                'name': self.coach_name
            },
            'completion': {
                'date': self.completion_date.isoformat() if self.completion_date else None,
                'grade': self.grade,
                'score': self.final_score
            },
            'files': {
                'pdf': self.certificate_pdf_url,
                'image': self.certificate_image_url
            },
            'verification': {
                'code': self.verification_code,
                'is_verified': self.is_verified
            },
            'sharing': {
                'is_public': self.is_public,
                'url': self.share_url,
                'linkedin_shared': self.shared_on_linkedin
            },
            'is_revoked': self.is_revoked,
            'issued_at': self.issued_at.isoformat() if self.issued_at else None
        }


class CertificateTemplate(db.Model):
    """Certificate design templates"""
    __tablename__ = 'certificate_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Template Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Design
    template_type = db.Column(db.String(50), default='standard')  # standard, professional, minimal, ornate
    
    # Layout
    orientation = db.Column(db.String(50), default='landscape')  # landscape, portrait
    background_image_url = db.Column(db.String(500))
    background_color = db.Column(db.String(7))  # Hex color
    
    # Typography
    font_family = db.Column(db.String(100), default='Georgia')
    title_font_size = db.Column(db.Integer, default=48)
    body_font_size = db.Column(db.Integer, default=24)
    
    # Content
    header_text = db.Column(db.String(500), default='Certificate of Completion')
    body_text = db.Column(db.Text)
    # "This certifies that {student_name} has successfully completed {course_title}"
    
    footer_text = db.Column(db.String(500))
    
    # Signature
    include_signature = db.Column(db.Boolean, default=True)
    signature_image_url = db.Column(db.String(500))
    signature_text = db.Column(db.String(255))  # Coach name
    
    # Branding
    include_logo = db.Column(db.Boolean, default=True)
    logo_url = db.Column(db.String(500))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_default = db.Column(db.Boolean, default=False)
    
    # Usage
    times_used = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='certificate_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'template_type': self.template_type,
            'layout': {
                'orientation': self.orientation,
                'background_image': self.background_image_url,
                'background_color': self.background_color
            },
            'typography': {
                'font_family': self.font_family,
                'title_size': self.title_font_size,
                'body_size': self.body_font_size
            },
            'content': {
                'header': self.header_text,
                'body': self.body_text,
                'footer': self.footer_text
            },
            'signature': {
                'include': self.include_signature,
                'image': self.signature_image_url,
                'text': self.signature_text
            },
            'branding': {
                'include_logo': self.include_logo,
                'logo_url': self.logo_url
            },
            'is_active': self.is_active,
            'is_default': self.is_default,
            'times_used': self.times_used
        }


class Assignment(db.Model):
    """Student assignments"""
    __tablename__ = 'assignments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Assignment Info
    title = db.Column(db.String(500), nullable=False)
    instructions = db.Column(db.Text, nullable=False)
    
    # Requirements
    submission_type = db.Column(db.String(50), nullable=False)
    # text, file_upload, video_upload, url, multi_part
    
    file_types_allowed = db.Column(db.JSON, default=[])  # [".pdf", ".docx", ".mp4"]
    max_file_size_mb = db.Column(db.Integer, default=100)
    
    # Grading
    total_points = db.Column(db.Integer, default=100)
    grading_rubric = db.Column(db.JSON, default={})
    # {"criteria": [{"name": "Technique", "points": 50}, {"name": "Form", "points": 50}]}
    
    # Deadlines
    due_date = db.Column(db.DateTime)
    accept_late = db.Column(db.Boolean, default=True)
    late_penalty_percentage = db.Column(db.Integer, default=10)  # Per day
    
    # Requirements
    required_to_complete_course = db.Column(db.Boolean, default=False)
    
    # Stats
    total_submissions = db.Column(db.Integer, default=0)
    average_score = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    lesson = db.relationship('Lesson', backref='lesson_assignment')
    course = db.relationship('Course', backref='course_assignments')
    
    def to_dict(self):
        return {
            'id': self.id,
            'lesson_id': self.lesson_id,
            'course_id': self.course_id,
            'title': self.title,
            'instructions': self.instructions,
            'submission': {
                'type': self.submission_type,
                'file_types': self.file_types_allowed,
                'max_size_mb': self.max_file_size_mb
            },
            'grading': {
                'points': self.total_points,
                'rubric': self.grading_rubric
            },
            'deadlines': {
                'due_date': self.due_date.isoformat() if self.due_date else None,
                'accept_late': self.accept_late,
                'late_penalty': self.late_penalty_percentage
            },
            'required': self.required_to_complete_course,
            'stats': {
                'submissions': self.total_submissions,
                'average_score': self.average_score
            }
        }


class AssignmentSubmission(db.Model):
    """Student assignment submissions"""
    __tablename__ = 'assignment_submissions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    assignment_id = db.Column(db.Integer, db.ForeignKey('assignments.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    
    # Submission
    submission_text = db.Column(db.Text)
    submission_url = db.Column(db.String(500))
    submission_files = db.Column(db.JSON, default=[])
    # [{"name": "video.mp4", "url": "...", "size": 50000000}]
    
    # Status
    status = db.Column(db.String(50), default='submitted')
    # draft, submitted, graded, returned_for_revision
    
    # Grading
    score = db.Column(db.Float)  # Out of total_points
    percentage = db.Column(db.Float)  # 0-100
    
    grade = db.Column(db.String(50))  # A, B, C or Pass/Fail
    
    # Feedback
    coach_feedback = db.Column(db.Text)
    rubric_scores = db.Column(db.JSON, default={})
    # {"Technique": 45, "Form": 48}
    
    # Graded By
    graded_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    graded_at = db.Column(db.DateTime)
    
    # Late Submission
    is_late = db.Column(db.Boolean, default=False)
    days_late = db.Column(db.Integer, default=0)
    penalty_applied = db.Column(db.Float, default=0)
    
    # Resubmission
    revision_number = db.Column(db.Integer, default=1)
    previous_submission_id = db.Column(db.Integer, db.ForeignKey('assignment_submissions.id'))
    
    # Timestamps
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    assignment = db.relationship('Assignment', backref='submissions')
    student = db.relationship('User', foreign_keys=[student_id], backref='assignment_submissions')
    graded_by = db.relationship('User', foreign_keys=[graded_by_id], backref='graded_submissions')
    enrollment = db.relationship('CourseEnrollment', backref='assignment_submissions')
    previous_submission = db.relationship('AssignmentSubmission', remote_side=[id], backref='revision')
    
    def to_dict(self):
        return {
            'id': self.id,
            'assignment_id': self.assignment_id,
            'student_id': self.student_id,
            'submission': {
                'text': self.submission_text,
                'url': self.submission_url,
                'files': self.submission_files
            },
            'status': self.status,
            'grading': {
                'score': self.score,
                'percentage': self.percentage,
                'grade': self.grade,
                'feedback': self.coach_feedback,
                'rubric_scores': self.rubric_scores
            },
            'graded_by_id': self.graded_by_id,
            'graded_at': self.graded_at.isoformat() if self.graded_at else None,
            'late': {
                'is_late': self.is_late,
                'days_late': self.days_late,
                'penalty': self.penalty_applied
            },
            'revision_number': self.revision_number,
            'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None
        }
