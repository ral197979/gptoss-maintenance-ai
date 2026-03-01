"""
Session Insights API Routes - v6.7.0
AI-generated session summaries, action items, and progress tracking
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.models.marketplace_models import db, Booking, User
from app.models.session_insight import SessionInsight, SessionInsightGenerator

insights_bp = Blueprint('insights', __name__, url_prefix='/api/v1/insights')


@insights_bp.route('/session/<int:booking_id>', methods=['GET'])
@jwt_required()
def get_session_insight(booking_id):
    """Get AI-generated insight for a session"""
    try:
        current_user_id = get_jwt_identity()
        
        # Verify access (coach or client)
        booking = Booking.query.get(booking_id)
        if not booking:
            return jsonify({'error': 'Booking not found'}), 404
        
        if booking.coach_id != current_user_id and booking.client_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        # Get or generate insight
        insight = SessionInsight.query.filter_by(booking_id=booking_id).first()
        
        if not insight:
            # Generate new insight
            insight = SessionInsightGenerator.generate_insight(booking_id)
        
        if not insight:
            return jsonify({'error': 'Failed to generate insight'}), 500
        
        # Include transcript only for coach
        include_transcript = (booking.coach_id == current_user_id)
        
        return jsonify({
            'success': True,
            'data': insight.to_dict(include_transcript=include_transcript)
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting session insight: {str(e)}")
        return jsonify({'error': 'Failed to get session insight'}), 500


@insights_bp.route('/session/<int:booking_id>/generate', methods=['POST'])
@jwt_required()
def generate_insight(booking_id):
    """
    Generate or regenerate insight for a session
    
    Body:
        {
            "transcript": "optional session transcript",
            "force_regenerate": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json() or {}
        
        # Verify coach access
        booking = Booking.query.get(booking_id)
        if not booking:
            return jsonify({'error': 'Booking not found'}), 404
        
        if booking.coach_id != current_user_id:
            return jsonify({'error': 'Only coach can generate insights'}), 403
        
        # Check if insight exists
        existing = SessionInsight.query.filter_by(booking_id=booking_id).first()
        force_regenerate = data.get('force_regenerate', False)
        
        if existing and not force_regenerate:
            return jsonify({
                'success': False,
                'error': 'Insight already exists. Use force_regenerate=true to override.'
            }), 400
        
        # Delete existing if regenerating
        if existing and force_regenerate:
            db.session.delete(existing)
            db.session.commit()
        
        # Generate insight
        transcript = data.get('transcript')
        insight = SessionInsightGenerator.generate_insight(booking_id, transcript)
        
        if not insight:
            return jsonify({'error': 'Failed to generate insight'}), 500
        
        return jsonify({
            'success': True,
            'message': 'Insight generated successfully',
            'data': insight.to_dict(include_transcript=True)
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error generating insight: {str(e)}")
        return jsonify({'error': 'Failed to generate insight'}), 500


@insights_bp.route('/session/<int:booking_id>', methods=['PUT'])
@jwt_required()
def update_insight(booking_id):
    """
    Update session insight (manual edits by coach)
    
    Body:
        {
            "summary": "...",
            "key_points": [...],
            "action_items": [...],
            "progress_notes": "...",
            "next_steps": [...]
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        # Verify coach access
        booking = Booking.query.get(booking_id)
        if not booking or booking.coach_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        # Get insight
        insight = SessionInsight.query.filter_by(booking_id=booking_id).first()
        if not insight:
            return jsonify({'error': 'Insight not found'}), 404
        
        # Update fields
        if 'summary' in data:
            insight.summary = data['summary']
        if 'key_points' in data:
            insight.key_points = data['key_points']
        if 'action_items' in data:
            insight.action_items = data['action_items']
        if 'progress_notes' in data:
            insight.progress_notes = data['progress_notes']
        if 'next_steps' in data:
            insight.next_steps = data['next_steps']
        
        insight.reviewed_by_coach = True
        insight.generation_method = 'hybrid'  # AI + manual edits
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Insight updated successfully',
            'data': insight.to_dict(include_transcript=True)
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating insight: {str(e)}")
        return jsonify({'error': 'Failed to update insight'}), 500


@insights_bp.route('/session/<int:booking_id>/share', methods=['POST'])
@jwt_required()
def share_insight(booking_id):
    """Share insight with client"""
    try:
        current_user_id = get_jwt_identity()
        
        # Verify coach access
        booking = Booking.query.get(booking_id)
        if not booking or booking.coach_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        # Get insight
        insight = SessionInsight.query.filter_by(booking_id=booking_id).first()
        if not insight:
            return jsonify({'error': 'Insight not found'}), 404
        
        # Mark as shared
        insight.shared_with_client = True
        db.session.commit()
        
        # Send notification to client
        try:
            from app.services.push_notification_service import PushNotificationService
            from app.email.email_service import EmailService
            
            client = User.query.get(booking.client_id)
            if client:
                # Email notification
                EmailService.send_email(
                    to=client.email,
                    subject='Session Insights Available',
                    template='session_insights_available',
                    language=client.preferred_language or 'en',
                    coach_name=f"{booking.coach.first_name} {booking.coach.last_name}",
                    session_date=booking.start_time.strftime('%B %d, %Y'),
                    view_link=f"{EmailService.WEB_BASE_URL}/bookings/{booking_id}"
                )
        except Exception as e:
            logger.warning(f"Failed to send notification: {e}")
        
        return jsonify({
            'success': True,
            'message': 'Insight shared with client',
            'data': insight.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error sharing insight: {str(e)}")
        return jsonify({'error': 'Failed to share insight'}), 500


@insights_bp.route('/client/progress', methods=['GET'])
@jwt_required()
def get_client_progress():
    """Get client's progress across all sessions"""
    try:
        current_user_id = get_jwt_identity()
        coach_id = request.args.get('coach_id', type=int)
        
        # Get completed bookings
        query = Booking.query.filter(
            Booking.client_id == current_user_id,
            Booking.status == 'completed'
        )
        
        if coach_id:
            query = query.filter_by(coach_id=coach_id)
        
        bookings = query.order_by(Booking.start_time.asc()).all()
        
        # Get insights for each session
        progress_timeline = []
        total_sessions = len(bookings)
        completed_action_items = 0
        total_action_items = 0
        
        for booking in bookings:
            insight = SessionInsight.query.filter_by(booking_id=booking.id).first()
            
            if insight and insight.shared_with_client:
                # Count action items
                if insight.action_items:
                    total_action_items += len(insight.action_items)
                    completed_action_items += len([
                        item for item in insight.action_items 
                        if item.get('status') == 'completed'
                    ])
                
                progress_timeline.append({
                    'session_number': bookings.index(booking) + 1,
                    'date': booking.start_time.isoformat(),
                    'coach': {
                        'id': booking.coach.id,
                        'name': f"{booking.coach.first_name} {booking.coach.last_name}"
                    },
                    'summary': insight.summary,
                    'key_points': insight.key_points,
                    'action_items': insight.action_items,
                    'sentiment': insight.sentiment_score,
                    'topics': insight.topics_discussed
                })
        
        # Calculate overall metrics
        sentiments = [
            session['sentiment'] for session in progress_timeline 
            if session.get('sentiment') is not None
        ]
        
        all_topics = []
        for session in progress_timeline:
            if session.get('topics'):
                all_topics.extend(session['topics'])
        
        from collections import Counter
        topic_distribution = dict(Counter(all_topics))
        
        return jsonify({
            'success': True,
            'data': {
                'summary': {
                    'total_sessions': total_sessions,
                    'sessions_with_insights': len(progress_timeline),
                    'avg_sentiment': round(sum(sentiments) / len(sentiments), 2) if sentiments else 0,
                    'action_items_completion_rate': round(
                        (completed_action_items / total_action_items * 100), 1
                    ) if total_action_items > 0 else 0,
                    'top_topics': sorted(
                        topic_distribution.items(), 
                        key=lambda x: x[1], 
                        reverse=True
                    )[:5]
                },
                'timeline': progress_timeline
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting client progress: {str(e)}")
        return jsonify({'error': 'Failed to get progress data'}), 500


@insights_bp.route('/coach/analytics', methods=['GET'])
@jwt_required()
def get_coach_analytics():
    """Get coach's session analytics"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        # Get all completed sessions with insights
        bookings = Booking.query.filter(
            Booking.coach_id == current_user_id,
            Booking.status == 'completed'
        ).all()
        
        insights = SessionInsight.query.join(Booking).filter(
            Booking.coach_id == current_user_id,
            SessionInsight.is_generated == True
        ).all()
        
        # Analytics
        total_insights = len(insights)
        shared_insights = len([i for i in insights if i.shared_with_client])
        reviewed_insights = len([i for i in insights if i.reviewed_by_coach])
        
        # Sentiment trends
        sentiments = [i.sentiment_score for i in insights if i.sentiment_score is not None]
        avg_sentiment = sum(sentiments) / len(sentiments) if sentiments else 0
        
        # Engagement trends
        engagements = [i.engagement_score for i in insights if i.engagement_score is not None]
        avg_engagement = sum(engagements) / len(engagements) if engagements else 0
        
        # Topic distribution
        all_topics = []
        for insight in insights:
            if insight.topics_discussed:
                all_topics.extend(insight.topics_discussed)
        
        from collections import Counter
        topic_counts = Counter(all_topics)
        
        return jsonify({
            'success': True,
            'data': {
                'overview': {
                    'total_sessions': len(bookings),
                    'total_insights_generated': total_insights,
                    'insights_shared': shared_insights,
                    'insights_reviewed': reviewed_insights,
                    'coverage_rate': round(
                        (total_insights / len(bookings) * 100), 1
                    ) if bookings else 0
                },
                'quality_metrics': {
                    'avg_sentiment': round(avg_sentiment, 2),
                    'avg_engagement': round(avg_engagement, 2)
                },
                'topics': {
                    'top_topics': dict(topic_counts.most_common(10)),
                    'total_unique_topics': len(topic_counts)
                }
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting coach analytics: {str(e)}")
        return jsonify({'error': 'Failed to get analytics'}), 500
