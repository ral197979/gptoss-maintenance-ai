"""
Referral System Service - v6.9.0
Business logic for referral tracking, rewards, and commissions
"""

import logging
import secrets
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ReferralService:
    """Service for managing referrals, rewards, and commissions"""
    
    @classmethod
    def create_referral_program(
        cls,
        coach_id: int,
        referrer_reward_type: str = 'credit',
        referrer_reward_value: float = 25.0,
        referee_reward_type: str = 'discount',
        referee_reward_value: float = 10.0,
        commission_enabled: bool = False,
        commission_percentage: float = 0,
        min_sessions_for_reward: int = 1
    ) -> 'ReferralProgram':
        """Create or update referral program for a coach"""
        from app.models.referral_system_models import ReferralProgram
        from app import db
        
        # Check for existing program
        program = ReferralProgram.query.filter_by(coach_id=coach_id).first()
        
        if program:
            # Update existing
            program.referrer_reward_type = referrer_reward_type
            program.referrer_reward_value = referrer_reward_value
            program.referee_reward_type = referee_reward_type
            program.referee_reward_value = referee_reward_value
            program.commission_enabled = commission_enabled
            program.commission_percentage = commission_percentage
            program.min_sessions_for_reward = min_sessions_for_reward
        else:
            # Create new
            program = ReferralProgram(
                coach_id=coach_id,
                referrer_reward_type=referrer_reward_type,
                referrer_reward_value=referrer_reward_value,
                referee_reward_type=referee_reward_type,
                referee_reward_value=referee_reward_value,
                commission_enabled=commission_enabled,
                commission_percentage=commission_percentage,
                min_sessions_for_reward=min_sessions_for_reward
            )
            db.session.add(program)
        
        db.session.commit()
        logger.info(f"Created/updated referral program for coach {coach_id}")
        return program
    
    @classmethod
    def generate_referral_code(cls, referrer_id: int, coach_id: int) -> 'Referral':
        """Generate a unique referral code and link"""
        from app.models.referral_system_models import Referral
        from app import db
        
        # Generate unique code
        code = secrets.token_urlsafe(8)
        link = f"https://coachconnect.com/ref/{code}"
        
        referral = Referral(
            referrer_id=referrer_id,
            coach_id=coach_id,
            referral_code=code,
            referral_link=link
        )
        
        db.session.add(referral)
        db.session.commit()
        
        logger.info(f"Generated referral code {code} for referrer {referrer_id}")
        return referral
    
    @classmethod
    def track_referral_click(cls, referral_code: str):
        """Track when someone clicks a referral link"""
        from app.models.referral_system_models import Referral
        from app import db
        
        referral = Referral.query.filter_by(referral_code=referral_code).first()
        if referral and not referral.clicked_at:
            referral.clicked_at = datetime.utcnow()
            db.session.commit()
    
    @classmethod
    def process_referral_signup(
        cls,
        referral_code: str,
        referee_id: int
    ) -> bool:
        """Process when a referred user signs up"""
        from app.models.referral_system_models import Referral
        from app import db
        
        referral = Referral.query.filter_by(referral_code=referral_code).first()
        if not referral:
            return False
        
        referral.referee_id = referee_id
        referral.status = 'signed_up'
        referral.signed_up_at = datetime.utcnow()
        
        db.session.commit()
        
        logger.info(f"Referral signup processed: {referral_code} -> user {referee_id}")
        return True
    
    @classmethod
    def process_referral_booking(
        cls,
        referral_id: int,
        booking_amount: float
    ):
        """Process when referee makes a booking"""
        from app.models.referral_system_models import Referral, ReferralProgram, ReferralCommission
        from app import db
        
        referral = Referral.query.get(referral_id)
        if not referral:
            return
        
        # Update referral metrics
        referral.total_bookings += 1
        referral.total_spend += booking_amount
        
        if referral.total_bookings == 1:
            referral.first_booking_at = datetime.utcnow()
        
        # Check if qualified for rewards
        program = ReferralProgram.query.filter_by(coach_id=referral.coach_id).first()
        if program:
            if referral.total_bookings >= program.min_sessions_for_reward:
                if not referral.qualified_at:
                    referral.status = 'qualified'
                    referral.qualified_at = datetime.utcnow()
                    
                    # Issue rewards
                    cls._issue_rewards(referral, program)
            
            # Process commission if enabled
            if program.commission_enabled and referral.commission_active:
                cls._process_commission(referral, booking_amount, program.commission_percentage)
        
        db.session.commit()
    
    @classmethod
    def _issue_rewards(cls, referral: 'Referral', program: 'ReferralProgram'):
        """Issue rewards to referrer and referee"""
        from app.models.referral_system_models import ReferralReward
        from app import db
        
        # Referrer reward
        if not referral.referrer_reward_issued:
            referrer_reward = ReferralReward(
                referral_id=referral.id,
                recipient_id=referral.referrer_id,
                reward_type=program.referrer_reward_type,
                reward_amount=program.referrer_reward_value,
                recipient_type='referrer',
                status='issued',
                expires_at=datetime.utcnow() + timedelta(days=365)
            )
            db.session.add(referrer_reward)
            
            referral.referrer_reward_issued = True
            referral.referrer_reward_amount = program.referrer_reward_value
            referral.referrer_reward_issued_at = datetime.utcnow()
        
        # Referee reward
        if not referral.referee_reward_issued and referral.referee_id:
            referee_reward = ReferralReward(
                referral_id=referral.id,
                recipient_id=referral.referee_id,
                reward_type=program.referee_reward_type,
                reward_amount=program.referee_reward_value,
                recipient_type='referee',
                status='issued',
                expires_at=datetime.utcnow() + timedelta(days=365)
            )
            db.session.add(referee_reward)
            
            referral.referee_reward_issued = True
            referral.referee_reward_amount = program.referee_reward_value
            referral.referee_reward_issued_at = datetime.utcnow()
        
        referral.status = 'rewarded'
        
        logger.info(f"Issued rewards for referral {referral.id}")
    
    @classmethod
    def _process_commission(cls, referral: 'Referral', booking_amount: float, commission_percentage: float):
        """Process commission for a booking"""
        from app.models.referral_system_models import ReferralCommission
        from app import db
        
        commission_amount = booking_amount * (commission_percentage / 100)
        
        commission = ReferralCommission(
            referral_id=referral.id,
            booking_id=None,  # Would be set from actual booking
            referrer_id=referral.referrer_id,
            booking_amount=booking_amount,
            commission_percentage=commission_percentage,
            commission_amount=commission_amount,
            status='approved'
        )
        
        db.session.add(commission)
        
        referral.commission_earned += commission_amount
        
        logger.info(f"Processed commission of ${commission_amount:.2f} for referral {referral.id}")
    
    @classmethod
    def get_referral_statistics(cls, referrer_id: int) -> Dict:
        """Get referral statistics for a user"""
        from app.models.referral_system_models import Referral
        
        referrals = Referral.query.filter_by(referrer_id=referrer_id).all()
        
        total_referrals = len(referrals)
        signed_up = sum(1 for r in referrals if r.status in ['signed_up', 'qualified', 'rewarded'])
        qualified = sum(1 for r in referrals if r.status in ['qualified', 'rewarded'])
        
        total_earned = sum(r.referrer_reward_amount or 0 for r in referrals if r.referrer_reward_issued)
        commission_earned = sum(r.commission_earned for r in referrals)
        
        conversion_rate = (signed_up / total_referrals * 100) if total_referrals > 0 else 0
        
        return {
            'total_referrals': total_referrals,
            'signed_up': signed_up,
            'qualified': qualified,
            'conversion_rate': round(conversion_rate, 1),
            'total_rewards_earned': total_earned,
            'total_commission_earned': commission_earned,
            'pending_commissions': sum(
                r.commission_earned - r.commission_paid 
                for r in referrals
            )
        }
    
    @classmethod
    def get_coach_referral_analytics(cls, coach_id: int) -> Dict:
        """Get referral analytics for a coach"""
        from app.models.referral_system_models import Referral
        
        referrals = Referral.query.filter_by(coach_id=coach_id).all()
        
        total_referrals = len(referrals)
        new_clients = sum(1 for r in referrals if r.status in ['qualified', 'rewarded'])
        total_revenue = sum(r.total_spend for r in referrals)
        
        # Average referral value
        avg_value = total_revenue / new_clients if new_clients > 0 else 0
        
        # Top referrers
        from collections import Counter
        referrer_counts = Counter([r.referrer_id for r in referrals if r.status in ['qualified', 'rewarded']])
        top_referrers = referrer_counts.most_common(5)
        
        return {
            'total_referrals': total_referrals,
            'new_clients_from_referrals': new_clients,
            'total_referral_revenue': total_revenue,
            'average_referral_value': round(avg_value, 2),
            'top_referrers': [{'user_id': uid, 'count': count} for uid, count in top_referrers]
        }
