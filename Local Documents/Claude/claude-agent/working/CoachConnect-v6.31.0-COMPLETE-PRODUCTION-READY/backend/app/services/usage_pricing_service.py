"""Usage Pricing Service - v6.3.0"""
from decimal import Decimal

class UsagePricingService:
    def calculate_session_price(self, coach_id, duration_minutes):
        base_rate = Decimal('100.00')
        price = (base_rate / 60) * duration_minutes
        return {'final_price': float(price)}

usage_pricing_service = UsagePricingService()
