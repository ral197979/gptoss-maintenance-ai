"""
AI Predictions & Recommendations - v6.31.0
Goal recommendations, progress predictions, risk alerts, and action plans
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class AIGoalRecommendation(db.Model):
    """AI-generated goal recommendations"""
    __tablename__ = 'ai_goal_recommendations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Client Analysis
    client_profile_summary = db.Column(db.Text)
    current_goals = db.Column(db.JSON, default=[])
    goal_history = db.Column(db.JSON, default=[])
    success_patterns = db.Column(db.JSON, default=[])
    failure_patterns = db.Column(db.JSON, default=[])
    
    # Recommended Goal
    recommended_goal_title = db.Column(db.String(500), nullable=False)
    recommended_goal_description = db.Column(db.Text)
    
    # SMART Goal Breakdown
    is_specific = db.Column(db.Boolean, default=True)
    specific_details = db.Column(db.Text)
    
    is_measurable = db.Column(db.Boolean, default=True)
    measurable_criteria = db.Column(db.Text)
    
    is_achievable = db.Column(db.Boolean, default=True)
    achievable_rationale = db.Column(db.Text)
    
    is_relevant = db.Column(db.Boolean, default=True)
    relevant_reasoning = db.Column(db.Text)
    
    is_timebound = db.Column(db.Boolean, default=True)
    timebound_deadline = db.Column(db.Text)
    
    # Why This Goal
    recommendation_rationale = db.Column(db.Text)
    # Detailed explanation of why this goal fits
    
    why_works_for_client = db.Column(db.JSON, default=[])
    # ["Previous successes with small habits", "Morning routine stable"]
    
    # Goal Pathway
    estimated_duration_days = db.Column(db.Integer)
    difficulty_level = db.Column(db.String(50))
    # easy, moderate, challenging, stretch
    
    success_probability = db.Column(db.Float)
    # 0-100
    
    # Progression Plan
    milestones = db.Column(db.JSON, default=[])
    # [{"day": 7, "milestone": "Complete first week"}, ...]
    
    next_steps_after_completion = db.Column(db.JSON, default=[])
    # What to progress to next
    
    # Potential Challenges
    predicted_challenges = db.Column(db.JSON, default=[])
    mitigation_strategies = db.Column(db.JSON, default=[])
    
    # Category
    goal_category = db.Column(db.String(100))
    # health, career, relationships, skills, mindset
    
    priority_level = db.Column(db.String(50))
    # low, medium, high, critical
    
    # AI Confidence
    confidence_score = db.Column(db.Float)
    
    # Coach Review
    coach_approved = db.Column(db.Boolean, default=False)
    coach_modified = db.Column(db.Boolean, default=False)
    modified_goal_text = db.Column(db.Text)
    coach_notes = db.Column(db.Text)
    
    # Client Status
    presented_to_client = db.Column(db.Boolean, default=False)
    presented_at = db.Column(db.DateTime)
    client_accepted = db.Column(db.Boolean, default=False)
    goal_created_id = db.Column(db.Integer)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_goal_recommendations')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_goal_recommendations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'analysis': {
                'profile': self.client_profile_summary,
                'current_goals': self.current_goals,
                'history': self.goal_history,
                'patterns': {
                    'success': self.success_patterns,
                    'failure': self.failure_patterns
                }
            },
            'goal': {
                'title': self.recommended_goal_title,
                'description': self.recommended_goal_description
            },
            'smart': {
                'specific': {'is': self.is_specific, 'details': self.specific_details},
                'measurable': {'is': self.is_measurable, 'criteria': self.measurable_criteria},
                'achievable': {'is': self.is_achievable, 'rationale': self.achievable_rationale},
                'relevant': {'is': self.is_relevant, 'reasoning': self.relevant_reasoning},
                'timebound': {'is': self.is_timebound, 'deadline': self.timebound_deadline}
            },
            'rationale': {
                'explanation': self.recommendation_rationale,
                'why_works': self.why_works_for_client
            },
            'pathway': {
                'duration': self.estimated_duration_days,
                'difficulty': self.difficulty_level,
                'success_probability': self.success_probability,
                'milestones': self.milestones,
                'next_steps': self.next_steps_after_completion
            },
            'challenges': {
                'predicted': self.predicted_challenges,
                'mitigations': self.mitigation_strategies
            },
            'category': self.goal_category,
            'priority': self.priority_level,
            'confidence': self.confidence_score,
            'coach': {
                'approved': self.coach_approved,
                'modified': self.coach_modified,
                'notes': self.coach_notes
            },
            'client': {
                'presented': self.presented_to_client,
                'accepted': self.client_accepted,
                'goal_id': self.goal_created_id
            }
        }


class AIProgressPrediction(db.Model):
    """AI-powered progress forecasting"""
    __tablename__ = 'ai_progress_predictions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'), nullable=False, index=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Prediction Date
    prediction_date = db.Column(db.Date, nullable=False, index=True)
    
    # Current State
    current_progress_percentage = db.Column(db.Float)
    days_into_goal = db.Column(db.Integer)
    total_goal_duration_days = db.Column(db.Integer)
    
    # Historical Performance
    average_weekly_progress = db.Column(db.Float)
    progress_trend = db.Column(db.String(50))
    # accelerating, steady, slowing, stalled
    
    consistency_score = db.Column(db.Float)
    # 0-100
    
    # Forecast
    predicted_completion_date = db.Column(db.Date)
    days_until_completion = db.Column(db.Integer)
    
    will_complete_on_time = db.Column(db.Boolean)
    completion_probability = db.Column(db.Float)
    # 0-100
    
    # Outcome Scenarios
    best_case_scenario = db.Column(db.JSON, default={})
    # {"completion_date": "...", "probability": 20}
    
    expected_scenario = db.Column(db.JSON, default={})
    # {"completion_date": "...", "probability": 60}
    
    worst_case_scenario = db.Column(db.JSON, default={})
    # {"completion_date": "...", "probability": 20}
    
    # Risk Assessment
    risk_level = db.Column(db.String(50))
    # low, medium, high, critical
    
    risk_factors = db.Column(db.JSON, default=[])
    # ["Progress slowing", "Missed 2 check-ins", etc.]
    
    # Plateau Detection
    is_plateauing = db.Column(db.Boolean, default=False)
    plateau_start_date = db.Column(db.Date)
    plateau_duration_days = db.Column(db.Integer)
    
    # Recommendations
    recommended_actions = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "action": "Increase check-in frequency",
    #     "rationale": "More accountability needed",
    #     "expected_impact": "15% faster progress"
    #   }
    # ]
    
    # Similar Clients
    similar_client_outcomes = db.Column(db.JSON, default={})
    # {"completed": 65, "abandoned": 20, "extended": 15}
    
    # AI Analysis
    key_success_factors = db.Column(db.JSON, default=[])
    key_risk_factors = db.Column(db.JSON, default=[])
    
    # Intervention Suggestions
    intervention_needed = db.Column(db.Boolean, default=False)
    intervention_type = db.Column(db.String(100))
    # adjustment, motivation, support, accountability
    
    intervention_urgency = db.Column(db.String(50))
    # low, medium, high, immediate
    
    # AI Confidence
    confidence_score = db.Column(db.Float)
    
    # Coach Action
    reviewed_by_coach = db.Column(db.Boolean, default=False)
    action_taken = db.Column(db.Boolean, default=False)
    action_notes = db.Column(db.Text)
    
    # Accuracy Tracking (post-completion)
    actual_completion_date = db.Column(db.Date)
    prediction_accuracy = db.Column(db.Float)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    goal = db.relationship('Goal', backref='ai_predictions')
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_progress_predictions')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_progress_predictions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'goal_id': self.goal_id,
            'date': self.prediction_date.isoformat() if self.prediction_date else None,
            'current': {
                'progress': self.current_progress_percentage,
                'days_in': self.days_into_goal,
                'total_days': self.total_goal_duration_days
            },
            'performance': {
                'weekly_progress': self.average_weekly_progress,
                'trend': self.progress_trend,
                'consistency': self.consistency_score
            },
            'forecast': {
                'completion_date': self.predicted_completion_date.isoformat() if self.predicted_completion_date else None,
                'days_until': self.days_until_completion,
                'on_time': self.will_complete_on_time,
                'probability': self.completion_probability
            },
            'scenarios': {
                'best': self.best_case_scenario,
                'expected': self.expected_scenario,
                'worst': self.worst_case_scenario
            },
            'risk': {
                'level': self.risk_level,
                'factors': self.risk_factors
            },
            'plateau': {
                'is_plateauing': self.is_plateauing,
                'start': self.plateau_start_date.isoformat() if self.plateau_start_date else None,
                'duration': self.plateau_duration_days
            },
            'recommendations': self.recommended_actions,
            'benchmarks': self.similar_client_outcomes,
            'factors': {
                'success': self.key_success_factors,
                'risk': self.key_risk_factors
            },
            'intervention': {
                'needed': self.intervention_needed,
                'type': self.intervention_type,
                'urgency': self.intervention_urgency
            },
            'confidence': self.confidence_score
        }


class AIClientRiskAlert(db.Model):
    """AI-generated client risk alerts"""
    __tablename__ = 'ai_client_risk_alerts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Alert Type
    alert_type = db.Column(db.String(100), nullable=False)
    # engagement_drop, progress_stall, sentiment_negative, missed_sessions,
    # payment_issue, churn_risk, crisis, goal_abandonment
    
    severity = db.Column(db.String(50), nullable=False)
    # low, medium, high, critical
    
    # Issue Detection
    issue_detected = db.Column(db.Text, nullable=False)
    # Human-readable description
    
    detected_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Evidence
    supporting_evidence = db.Column(db.JSON, default=[])
    # [
    #   {"type": "engagement", "detail": "No logins for 14 days"},
    #   {"type": "communication", "detail": "Last message 21 days ago"}
    # ]
    
    # Risk Assessment
    risk_score = db.Column(db.Float)
    # 0-100
    
    likelihood_of_churn = db.Column(db.Float)
    # 0-100
    
    # Impact Analysis
    potential_impact = db.Column(db.Text)
    estimated_revenue_at_risk = db.Column(db.Float)
    
    # Root Cause Analysis
    probable_root_causes = db.Column(db.JSON, default=[])
    
    # Recommended Actions
    immediate_actions = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "action": "Schedule check-in call",
    #     "priority": "high",
    #     "timing": "within 24 hours"
    #   }
    # ]
    
    preventive_measures = db.Column(db.JSON, default=[])
    
    # Similar Cases
    similar_cases_outcome = db.Column(db.JSON, default={})
    # {"recovered": 45, "churned": 55}
    
    # Coach Response
    acknowledged_by_coach = db.Column(db.Boolean, default=False)
    acknowledged_at = db.Column(db.DateTime)
    
    action_taken = db.Column(db.Boolean, default=False)
    action_description = db.Column(db.Text)
    action_taken_at = db.Column(db.DateTime)
    
    # Resolution
    status = db.Column(db.String(50), default='active')
    # active, in_progress, resolved, escalated, false_positive
    
    resolved_at = db.Column(db.DateTime)
    resolution_outcome = db.Column(db.String(100))
    # client_recovered, client_churned, false_alarm
    
    # AI Confidence
    confidence_score = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_risk_alerts')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_risk_alerts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'alert': {
                'type': self.alert_type,
                'severity': self.severity,
                'issue': self.issue_detected,
                'detected_at': self.detected_at.isoformat() if self.detected_at else None
            },
            'evidence': self.supporting_evidence,
            'risk': {
                'score': self.risk_score,
                'churn_likelihood': self.likelihood_of_churn
            },
            'impact': {
                'description': self.potential_impact,
                'revenue_at_risk': self.estimated_revenue_at_risk
            },
            'root_causes': self.probable_root_causes,
            'actions': {
                'immediate': self.immediate_actions,
                'preventive': self.preventive_measures
            },
            'benchmarks': self.similar_cases_outcome,
            'coach_response': {
                'acknowledged': self.acknowledged_by_coach,
                'action_taken': self.action_taken,
                'description': self.action_description
            },
            'status': self.status,
            'resolution': self.resolution_outcome,
            'confidence': self.confidence_score
        }


class AIActionPlan(db.Model):
    """AI-generated personalized action plans"""
    __tablename__ = 'ai_action_plans'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'), index=True)
    
    # Plan Info
    plan_title = db.Column(db.String(500), nullable=False)
    plan_description = db.Column(db.Text)
    
    # Time Period
    plan_start_date = db.Column(db.Date, nullable=False)
    plan_end_date = db.Column(db.Date, nullable=False)
    duration_days = db.Column(db.Integer)
    
    # Plan Type
    plan_type = db.Column(db.String(100))
    # weekly, monthly, milestone_based, custom
    
    # Focus Areas
    primary_focus = db.Column(db.String(500))
    secondary_focuses = db.Column(db.JSON, default=[])
    
    # Daily/Weekly Actions
    action_items = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {
    #     "day": 1,
    #     "action": "Morning 10-min walk",
    #     "time": "07:00",
    #     "duration_min": 10,
    #     "difficulty": "easy",
    #     "instructions": "..."
    #   }
    # ]
    
    # Progressive Difficulty
    difficulty_progression = db.Column(db.String(50))
    # linear, gradual, plateau_breakthrough, custom
    
    week_by_week_breakdown = db.Column(db.JSON, default=[])
    
    # Success Metrics
    success_criteria = db.Column(db.JSON, default=[])
    # [
    #   {"metric": "Complete 6 of 7 daily walks", "target": "85%"}
    # ]
    
    # Personalization
    personalization_factors = db.Column(db.JSON, default={})
    # {
    #   "schedule_preference": "morning",
    #   "difficulty_preference": "gradual",
    #   "accountability_need": "high"
    # }
    
    # Potential Obstacles
    anticipated_obstacles = db.Column(db.JSON, default=[])
    contingency_plans = db.Column(db.JSON, default=[])
    
    # Support Resources
    recommended_resources = db.Column(db.JSON, default=[])
    
    # Check-In Schedule
    check_in_frequency = db.Column(db.String(50))
    # daily, every_3_days, weekly, biweekly
    
    check_in_points = db.Column(db.JSON, default=[])
    # [{"day": 7, "focus": "First week review"}, ...]
    
    # Adjustment Triggers
    adjustment_triggers = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "condition": "Missed 3 consecutive days",
    #     "adjustment": "Reduce difficulty"
    #   }
    # ]
    
    # AI Rationale
    why_this_plan = db.Column(db.Text)
    expected_outcomes = db.Column(db.JSON, default=[])
    
    # Coach Customization
    coach_approved = db.Column(db.Boolean, default=False)
    coach_modified = db.Column(db.Boolean, default=False)
    coach_modifications = db.Column(db.Text)
    
    # Client Status
    sent_to_client = db.Column(db.Boolean, default=False)
    sent_at = db.Column(db.DateTime)
    client_accepted = db.Column(db.Boolean, default=False)
    client_started = db.Column(db.Boolean, default=False)
    
    # Progress Tracking
    completion_percentage = db.Column(db.Float, default=0)
    days_completed = db.Column(db.Integer, default=0)
    adherence_rate = db.Column(db.Float)
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, approved, active, completed, abandoned, paused
    
    # Results
    final_outcome = db.Column(db.String(100))
    # successful, partially_successful, unsuccessful
    
    actual_vs_predicted = db.Column(db.JSON, default={})
    
    # AI Model
    ai_model = db.Column(db.String(100), default='gpt-4')
    confidence_score = db.Column(db.Float)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_action_plans')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_action_plans')
    goal = db.relationship('Goal', backref='ai_action_plans')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'goal_id': self.goal_id,
            'plan': {
                'title': self.plan_title,
                'description': self.plan_description,
                'type': self.plan_type
            },
            'period': {
                'start': self.plan_start_date.isoformat() if self.plan_start_date else None,
                'end': self.plan_end_date.isoformat() if self.plan_end_date else None,
                'duration': self.duration_days
            },
            'focus': {
                'primary': self.primary_focus,
                'secondary': self.secondary_focuses
            },
            'actions': self.action_items,
            'progression': {
                'difficulty': self.difficulty_progression,
                'weekly': self.week_by_week_breakdown
            },
            'success': {
                'criteria': self.success_criteria,
                'expected_outcomes': self.expected_outcomes
            },
            'personalization': self.personalization_factors,
            'obstacles': {
                'anticipated': self.anticipated_obstacles,
                'contingencies': self.contingency_plans
            },
            'support': {
                'resources': self.recommended_resources,
                'check_in_frequency': self.check_in_frequency,
                'check_in_points': self.check_in_points
            },
            'adjustments': self.adjustment_triggers,
            'rationale': self.why_this_plan,
            'coach': {
                'approved': self.coach_approved,
                'modified': self.coach_modified,
                'modifications': self.coach_modifications
            },
            'client': {
                'sent': self.sent_to_client,
                'accepted': self.client_accepted,
                'started': self.client_started
            },
            'progress': {
                'completion': self.completion_percentage,
                'days_done': self.days_completed,
                'adherence': self.adherence_rate
            },
            'status': self.status,
            'outcome': self.final_outcome
        }


class AIAssistantAnalytics(db.Model):
    """AI assistant usage and performance analytics"""
    __tablename__ = 'ai_assistant_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    
    # Session Prep Usage
    session_preps_generated = db.Column(db.Integer, default=0)
    session_preps_viewed = db.Column(db.Integer, default=0)
    session_prep_avg_rating = db.Column(db.Float)
    time_saved_session_prep_minutes = db.Column(db.Integer, default=0)
    
    # Smart Replies
    smart_replies_generated = db.Column(db.Integer, default=0)
    smart_replies_used = db.Column(db.Integer, default=0)
    smart_reply_usage_rate = db.Column(db.Float)
    smart_reply_avg_rating = db.Column(db.Float)
    time_saved_replies_minutes = db.Column(db.Integer, default=0)
    
    # Meeting Summaries
    meeting_summaries_generated = db.Column(db.Integer, default=0)
    meeting_summaries_edited = db.Column(db.Integer, default=0)
    meeting_summary_edit_rate = db.Column(db.Float)
    meeting_summary_avg_rating = db.Column(db.Float)
    time_saved_summaries_minutes = db.Column(db.Integer, default=0)
    
    # Content Suggestions
    content_suggestions_made = db.Column(db.Integer, default=0)
    content_suggestions_approved = db.Column(db.Integer, default=0)
    content_suggestions_sent = db.Column(db.Integer, default=0)
    content_approval_rate = db.Column(db.Float)
    
    # Goal Recommendations
    goal_recommendations_generated = db.Column(db.Integer, default=0)
    goal_recommendations_accepted = db.Column(db.Integer, default=0)
    goal_recommendation_acceptance_rate = db.Column(db.Float)
    
    # Progress Predictions
    progress_predictions_generated = db.Column(db.Integer, default=0)
    progress_predictions_accurate = db.Column(db.Integer, default=0)
    prediction_accuracy_rate = db.Column(db.Float)
    
    # Risk Alerts
    risk_alerts_generated = db.Column(db.Integer, default=0)
    risk_alerts_acted_on = db.Column(db.Integer, default=0)
    risk_alert_action_rate = db.Column(db.Float)
    clients_saved_from_churn = db.Column(db.Integer, default=0)
    
    # Action Plans
    action_plans_generated = db.Column(db.Integer, default=0)
    action_plans_sent = db.Column(db.Integer, default=0)
    action_plans_completed = db.Column(db.Integer, default=0)
    action_plan_completion_rate = db.Column(db.Float)
    
    # Overall Impact
    total_time_saved_minutes = db.Column(db.Integer, default=0)
    total_time_saved_hours = db.Column(db.Float)
    estimated_value_dollars = db.Column(db.Float)
    
    # Quality Metrics
    overall_ai_satisfaction = db.Column(db.Float)
    ai_accuracy_score = db.Column(db.Float)
    ai_helpfulness_score = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='ai_assistant_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'analytics_date', name='uq_coach_date_ai'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'session_prep': {
                'generated': self.session_preps_generated,
                'viewed': self.session_preps_viewed,
                'avg_rating': self.session_prep_avg_rating,
                'time_saved': self.time_saved_session_prep_minutes
            },
            'smart_replies': {
                'generated': self.smart_replies_generated,
                'used': self.smart_replies_used,
                'usage_rate': self.smart_reply_usage_rate,
                'avg_rating': self.smart_reply_avg_rating,
                'time_saved': self.time_saved_replies_minutes
            },
            'summaries': {
                'generated': self.meeting_summaries_generated,
                'edited': self.meeting_summaries_edited,
                'edit_rate': self.meeting_summary_edit_rate,
                'avg_rating': self.meeting_summary_avg_rating,
                'time_saved': self.time_saved_summaries_minutes
            },
            'content': {
                'suggested': self.content_suggestions_made,
                'approved': self.content_suggestions_approved,
                'sent': self.content_suggestions_sent,
                'approval_rate': self.content_approval_rate
            },
            'goals': {
                'generated': self.goal_recommendations_generated,
                'accepted': self.goal_recommendations_accepted,
                'acceptance_rate': self.goal_recommendation_acceptance_rate
            },
            'predictions': {
                'generated': self.progress_predictions_generated,
                'accurate': self.progress_predictions_accurate,
                'accuracy_rate': self.prediction_accuracy_rate
            },
            'risk_alerts': {
                'generated': self.risk_alerts_generated,
                'acted_on': self.risk_alerts_acted_on,
                'action_rate': self.risk_alert_action_rate,
                'clients_saved': self.clients_saved_from_churn
            },
            'action_plans': {
                'generated': self.action_plans_generated,
                'sent': self.action_plans_sent,
                'completed': self.action_plans_completed,
                'completion_rate': self.action_plan_completion_rate
            },
            'impact': {
                'time_saved_minutes': self.total_time_saved_minutes,
                'time_saved_hours': self.total_time_saved_hours,
                'value_dollars': self.estimated_value_dollars
            },
            'quality': {
                'satisfaction': self.overall_ai_satisfaction,
                'accuracy': self.ai_accuracy_score,
                'helpfulness': self.ai_helpfulness_score
            }
        }
