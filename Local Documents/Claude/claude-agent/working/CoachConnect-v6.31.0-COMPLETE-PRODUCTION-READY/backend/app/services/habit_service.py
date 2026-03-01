"""
Habit Tracking Service - v6.9.0
Business logic for daily habit logging and streak tracking
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class HabitService:
    """Service for managing habits and streak tracking"""
    
    # Milestone days for celebrations
    MILESTONE_DAYS = [7, 14, 21, 30, 50, 75, 100, 200, 365]
    
    @classmethod
    def create_habit(
        cls,
        client_id: int,
        title: str,
        coach_id: int = None,
        description: str = None,
        category: str = None,
        icon: str = '⭐',
        color: str = '#3B82F6',
        frequency_type: str = 'daily',
        tracking_type: str = 'boolean',
        target_value: float = None,
        unit: str = None,
        reminder_enabled: bool = False,
        reminder_time: str = None
    ) -> 'Habit':
        """
        Create a new habit
        
        Args:
            client_id: Client tracking habit
            title: Habit title
            coach_id: Optional coach
            description: Habit description
            category: Category
            icon: Display icon/emoji
            color: Hex color
            frequency_type: daily, weekly, custom
            tracking_type: boolean, numeric, duration
            target_value: Daily target if numeric
            unit: Unit of measurement
            reminder_enabled: Enable reminders
            reminder_time: Reminder time (HH:MM)
            
        Returns:
            Habit instance
        """
        from app.models.habit_tracker_models import Habit
        from app import db
        
        habit = Habit(
            client_id=client_id,
            coach_id=coach_id,
            title=title,
            description=description,
            category=category,
            icon=icon,
            color=color,
            frequency_type=frequency_type,
            tracking_type=tracking_type,
            target_value=target_value,
            unit=unit,
            reminder_enabled=reminder_enabled,
            reminder_time=reminder_time
        )
        
        db.session.add(habit)
        db.session.commit()
        
        logger.info(f"Created habit '{title}' for client {client_id}")
        return habit
    
    @classmethod
    def log_habit(
        cls,
        habit_id: int,
        log_date: date,
        completed: bool,
        value: float = None,
        note: str = None,
        mood: str = None,
        time_of_day: str = None
    ) -> 'HabitLog':
        """
        Log habit completion for a date
        
        Args:
            habit_id: Habit being logged
            log_date: Date of completion
            completed: Whether completed
            value: Value if numeric tracking
            note: Optional note
            mood: Mood during activity
            time_of_day: When completed
            
        Returns:
            HabitLog instance
        """
        from app.models.habit_tracker_models import Habit, HabitLog
        from app import db
        
        # Check for existing log
        existing_log = HabitLog.query.filter_by(
            habit_id=habit_id,
            log_date=log_date
        ).first()
        
        if existing_log:
            # Update existing
            existing_log.completed = completed
            existing_log.value = value
            existing_log.note = note
            existing_log.mood = mood
            existing_log.time_of_day = time_of_day
            log = existing_log
        else:
            # Create new
            log = HabitLog(
                habit_id=habit_id,
                log_date=log_date,
                completed=completed,
                value=value,
                note=note,
                mood=mood,
                time_of_day=time_of_day
            )
            db.session.add(log)
        
        db.session.commit()
        
        # Update streak if logging today or yesterday
        if log_date >= date.today() - timedelta(days=1):
            cls._update_streak(habit_id)
        
        logger.info(f"Logged habit {habit_id} for {log_date}")
        return log
    
    @classmethod
    def _update_streak(cls, habit_id: int):
        """Recalculate and update habit streak"""
        from app.models.habit_tracker_models import Habit, HabitLog, HabitStreak
        from app import db
        
        habit = Habit.query.get(habit_id)
        if not habit:
            return
        
        # Get all completed logs in chronological order
        logs = HabitLog.query.filter_by(
            habit_id=habit_id,
            completed=True
        ).order_by(HabitLog.log_date.desc()).all()
        
        if not logs:
            habit.current_streak = 0
            db.session.commit()
            return
        
        # Calculate current streak
        current_streak = 0
        expected_date = date.today()
        
        for log in logs:
            if log.log_date == expected_date or log.log_date == expected_date - timedelta(days=1):
                current_streak += 1
                expected_date = log.log_date - timedelta(days=1)
            else:
                break
        
        # Update habit
        old_streak = habit.current_streak
        habit.current_streak = current_streak
        habit.total_completions = len(logs)
        
        if current_streak > habit.longest_streak:
            habit.longest_streak = current_streak
        
        # Check for milestone
        if current_streak in cls.MILESTONE_DAYS and current_streak != old_streak:
            cls._create_streak_milestone(habit_id, current_streak)
        
        db.session.commit()
    
    @classmethod
    def _create_streak_milestone(cls, habit_id: int, streak_count: int):
        """Create milestone record for streak achievement"""
        from app.models.habit_tracker_models import HabitStreak, Habit
        from app import db
        
        habit = Habit.query.get(habit_id)
        
        # End current streak record
        current = HabitStreak.query.filter_by(
            habit_id=habit_id,
            is_current=True
        ).first()
        
        if current:
            current.is_current = False
            if not current.end_date:
                current.end_date = date.today()
        
        # Create new streak record
        streak = HabitStreak(
            habit_id=habit_id,
            streak_count=streak_count,
            start_date=date.today() - timedelta(days=streak_count - 1),
            is_current=True,
            is_record=streak_count == habit.longest_streak,
            milestone_reached=streak_count,
            celebration_shown=False
        )
        
        db.session.add(streak)
        logger.info(f"Milestone: {streak_count}-day streak for habit {habit_id}")
    
    @classmethod
    def get_habit_calendar(
        cls,
        habit_id: int,
        start_date: date,
        end_date: date
    ) -> Dict:
        """
        Get habit completion calendar for date range
        
        Returns:
            Dict with dates as keys, completion status as values
        """
        from app.models.habit_tracker_models import HabitLog
        
        logs = HabitLog.query.filter_by(habit_id=habit_id).filter(
            HabitLog.log_date >= start_date,
            HabitLog.log_date <= end_date
        ).all()
        
        calendar = {}
        for log in logs:
            calendar[log.log_date.isoformat()] = {
                'completed': log.completed,
                'value': log.value,
                'mood': log.mood
            }
        
        return calendar
    
    @classmethod
    def get_habit_statistics(cls, habit_id: int) -> Dict:
        """Get comprehensive habit statistics"""
        from app.models.habit_tracker_models import Habit, HabitLog
        
        habit = Habit.query.get(habit_id)
        if not habit:
            return None
        
        # Get all logs
        total_logs = HabitLog.query.filter_by(habit_id=habit_id).count()
        completed_logs = HabitLog.query.filter_by(
            habit_id=habit_id,
            completed=True
        ).count()
        
        # Calculate completion rate
        days_since_start = (date.today() - habit.start_date).days + 1 if habit.start_date else 0
        expected_completions = days_since_start
        
        completion_rate = 0
        if expected_completions > 0:
            completion_rate = (completed_logs / expected_completions) * 100
        
        # Last 7 days
        week_ago = date.today() - timedelta(days=7)
        last_week_logs = HabitLog.query.filter_by(
            habit_id=habit_id,
            completed=True
        ).filter(HabitLog.log_date >= week_ago).count()
        
        # Last 30 days
        month_ago = date.today() - timedelta(days=30)
        last_month_logs = HabitLog.query.filter_by(
            habit_id=habit_id,
            completed=True
        ).filter(HabitLog.log_date >= month_ago).count()
        
        return {
            'current_streak': habit.current_streak,
            'longest_streak': habit.longest_streak,
            'total_completions': completed_logs,
            'completion_rate': round(completion_rate, 1),
            'last_7_days': last_week_logs,
            'last_30_days': last_month_logs,
            'days_tracked': days_since_start
        }
    
    @classmethod
    def create_from_template(
        cls,
        template_id: int,
        client_id: int,
        coach_id: int = None
    ) -> 'Habit':
        """Create habit from template"""
        from app.models.habit_tracker_models import HabitTemplate, Habit
        from app import db
        
        template = HabitTemplate.query.get(template_id)
        if not template:
            raise ValueError("Template not found")
        
        habit = Habit(
            client_id=client_id,
            coach_id=coach_id,
            title=template.title,
            description=template.description,
            category=template.category,
            icon=template.default_icon,
            color=template.default_color,
            frequency_type=template.default_frequency,
            target_days_per_week=template.default_target_days or 7,
            tracking_type=template.tracking_type
        )
        
        db.session.add(habit)
        
        # Increment usage
        template.use_count += 1
        
        db.session.commit()
        
        logger.info(f"Created habit from template {template_id}")
        return habit
    
    @classmethod
    def get_habit_insights(cls, habit_id: int) -> Dict:
        """Get behavioral insights from habit data"""
        from app.models.habit_tracker_models import HabitLog
        from collections import Counter
        
        logs = HabitLog.query.filter_by(
            habit_id=habit_id,
            completed=True
        ).all()
        
        if not logs:
            return {}
        
        # Most productive time of day
        times = [log.time_of_day for log in logs if log.time_of_day]
        most_productive_time = Counter(times).most_common(1)[0][0] if times else None
        
        # Best mood correlation
        moods = [log.mood for log in logs if log.mood]
        common_mood = Counter(moods).most_common(1)[0][0] if moods else None
        
        # Day of week analysis
        day_counts = Counter([log.log_date.weekday() for log in logs])
        best_day = max(day_counts, key=day_counts.get) if day_counts else None
        
        days_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        return {
            'most_productive_time': most_productive_time,
            'common_mood': common_mood,
            'best_day_of_week': days_of_week[best_day] if best_day is not None else None,
            'total_data_points': len(logs)
        }
