"""
Advanced Analytics Services - v6.10.0
A/B Testing, Forecasting, Cohort Analysis, and Automated Reporting
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional
import random
import math

logger = logging.getLogger(__name__)


class ABTestingService:
    """Service for A/B testing experiments"""
    
    @classmethod
    def create_test(
        cls,
        coach_id: int,
        name: str,
        test_type: str,
        control_variant: Dict,
        test_variants: List[Dict],
        primary_metric: str,
        min_sample_size: int = 100
    ) -> 'ABTest':
        """Create new A/B test"""
        from app.models.ab_testing_models import ABTest
        from app import db
        
        # Calculate traffic allocation
        total_variants = 1 + len(test_variants)  # control + test variants
        allocation_per_variant = 100 / total_variants
        
        traffic_allocation = {
            'control': allocation_per_variant
        }
        for i, variant in enumerate(test_variants):
            traffic_allocation[variant['name']] = allocation_per_variant
        
        test = ABTest(
            coach_id=coach_id,
            name=name,
            test_type=test_type,
            control_variant=control_variant,
            test_variants=test_variants,
            primary_metric=primary_metric,
            traffic_allocation=traffic_allocation,
            min_sample_size=min_sample_size,
            status='draft'
        )
        
        db.session.add(test)
        db.session.commit()
        
        logger.info(f"Created A/B test '{name}' for coach {coach_id}")
        return test
    
    @classmethod
    def assign_variant(cls, test_id: int, user_id: int) -> Dict:
        """Assign user to a test variant"""
        from app.models.ab_testing_models import ABTest, ABTestVariantExposure
        from app import db
        
        test = ABTest.query.get(test_id)
        if not test or test.status != 'running':
            return None
        
        # Check if already assigned
        existing = ABTestVariantExposure.query.filter_by(
            test_id=test_id,
            user_id=user_id
        ).first()
        
        if existing:
            return {
                'variant_name': existing.variant_name,
                'variant_data': existing.variant_data
            }
        
        # Assign new variant based on traffic allocation
        rand = random.random() * 100
        cumulative = 0
        
        for variant_name, percentage in test.traffic_allocation.items():
            cumulative += percentage
            if rand <= cumulative:
                if variant_name == 'control':
                    variant_data = test.control_variant
                else:
                    variant_data = next(v for v in test.test_variants if v['name'] == variant_name)
                
                exposure = ABTestVariantExposure(
                    test_id=test_id,
                    user_id=user_id,
                    variant_name=variant_name,
                    variant_data=variant_data
                )
                db.session.add(exposure)
                db.session.commit()
                
                return {
                    'variant_name': variant_name,
                    'variant_data': variant_data
                }
        
        return None
    
    @classmethod
    def calculate_results(cls, test_id: int):
        """Calculate statistical results for A/B test"""
        from app.models.ab_testing_models import ABTest, ABTestVariantExposure, ABTestResult
        from app import db
        
        test = ABTest.query.get(test_id)
        if not test:
            return
        
        # Get all exposures
        exposures = ABTestVariantExposure.query.filter_by(test_id=test_id).all()
        
        # Group by variant
        variants = {}
        for exposure in exposures:
            if exposure.variant_name not in variants:
                variants[exposure.variant_name] = {
                    'exposures': [],
                    'conversions': 0,
                    'revenue': 0
                }
            variants[exposure.variant_name]['exposures'].append(exposure)
            if exposure.converted:
                variants[exposure.variant_name]['conversions'] += 1
                variants[exposure.variant_name]['revenue'] += exposure.conversion_value or 0
        
        # Calculate metrics for each variant
        control_conversion_rate = None
        
        for variant_name, data in variants.items():
            total_exposures = len(data['exposures'])
            conversions = data['conversions']
            conversion_rate = (conversions / total_exposures) if total_exposures > 0 else 0
            
            # Calculate revenue metrics
            total_revenue = data['revenue']
            avg_revenue_per_user = total_revenue / total_exposures if total_exposures > 0 else 0
            avg_revenue_per_conversion = total_revenue / conversions if conversions > 0 else 0
            
            # Statistical analysis
            std_error = math.sqrt(conversion_rate * (1 - conversion_rate) / total_exposures) if total_exposures > 0 else 0
            confidence_interval_lower = conversion_rate - (1.96 * std_error)
            confidence_interval_upper = conversion_rate + (1.96 * std_error)
            
            # Store control conversion rate
            is_control = variant_name == 'control'
            if is_control:
                control_conversion_rate = conversion_rate
            
            # Calculate lift
            lift_percentage = None
            if control_conversion_rate and not is_control:
                lift_percentage = ((conversion_rate - control_conversion_rate) / control_conversion_rate * 100)
            
            # Calculate p-value (simplified z-test)
            p_value = None
            if control_conversion_rate and not is_control:
                pooled_rate = (variants['control']['conversions'] + conversions) / (len(variants['control']['exposures']) + total_exposures)
                se = math.sqrt(pooled_rate * (1 - pooled_rate) * (1/len(variants['control']['exposures']) + 1/total_exposures))
                if se > 0:
                    z = (conversion_rate - control_conversion_rate) / se
                    # Approximate p-value from z-score
                    p_value = 2 * (1 - cls._normal_cdf(abs(z)))
            
            # Update or create result
            result = ABTestResult.query.filter_by(
                test_id=test_id,
                variant_name=variant_name
            ).first()
            
            if result:
                result.total_exposures = total_exposures
                result.total_conversions = conversions
                result.conversion_rate = conversion_rate
                result.total_revenue = total_revenue
                result.avg_revenue_per_user = avg_revenue_per_user
                result.avg_revenue_per_conversion = avg_revenue_per_conversion
                result.std_error = std_error
                result.confidence_interval_lower = confidence_interval_lower
                result.confidence_interval_upper = confidence_interval_upper
                result.p_value = p_value
                result.lift_percentage = lift_percentage
                result.calculated_at = datetime.utcnow()
            else:
                result = ABTestResult(
                    test_id=test_id,
                    variant_name=variant_name,
                    is_control=is_control,
                    total_exposures=total_exposures,
                    total_conversions=conversions,
                    conversion_rate=conversion_rate,
                    total_revenue=total_revenue,
                    avg_revenue_per_user=avg_revenue_per_user,
                    avg_revenue_per_conversion=avg_revenue_per_conversion,
                    std_error=std_error,
                    confidence_interval_lower=confidence_interval_lower,
                    confidence_interval_upper=confidence_interval_upper,
                    p_value=p_value,
                    lift_percentage=lift_percentage
                )
                db.session.add(result)
        
        db.session.commit()
        
        # Determine winner (if statistically significant)
        cls._determine_winner(test_id)
    
    @classmethod
    def _normal_cdf(cls, x: float) -> float:
        """Approximate cumulative distribution function for normal distribution"""
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
    
    @classmethod
    def _determine_winner(cls, test_id: int):
        """Determine if there's a statistically significant winner"""
        from app.models.ab_testing_models import ABTest, ABTestResult
        from app import db
        
        test = ABTest.query.get(test_id)
        results = ABTestResult.query.filter_by(test_id=test_id).all()
        
        # Find best non-control variant
        best_variant = None
        best_lift = 0
        
        for result in results:
            if not result.is_control and result.p_value and result.p_value < 0.05:
                if result.lift_percentage and result.lift_percentage > best_lift:
                    best_lift = result.lift_percentage
                    best_variant = result
        
        if best_variant:
            best_variant.is_winner = True
            test.winning_variant = best_variant.variant_name
            test.confidence_score = 1 - best_variant.p_value
            test.is_statistically_significant = True
        
        db.session.commit()


class ForecastingService:
    """Service for revenue and booking forecasting"""
    
    @classmethod
    def generate_forecast(
        cls,
        coach_id: int,
        forecast_date: date,
        forecast_period: str = 'month'
    ) -> 'RevenueForecast':
        """Generate revenue forecast using historical data"""
        from app.models.business_intelligence_models import RevenueForecast, RevenueMetric
        from app import db
        
        # Get historical data (last 90 days)
        end_date = date.today()
        start_date = end_date - timedelta(days=90)
        
        historical_metrics = RevenueMetric.query.filter_by(
            coach_id=coach_id,
            period_type='daily'
        ).filter(
            RevenueMetric.metric_date >= start_date,
            RevenueMetric.metric_date <= end_date
        ).order_by(RevenueMetric.metric_date).all()
        
        if not historical_metrics:
            return None
        
        # Simple linear regression for prediction
        revenues = [m.gross_revenue for m in historical_metrics]
        avg_revenue = sum(revenues) / len(revenues)
        
        # Calculate trend
        n = len(revenues)
        x_mean = n / 2
        y_mean = avg_revenue
        
        numerator = sum((i - x_mean) * (revenues[i] - y_mean) for i in range(n))
        denominator = sum((i - x_mean) ** 2 for i in range(n))
        
        slope = numerator / denominator if denominator != 0 else 0
        
        # Predict for future period
        days_ahead = 30 if forecast_period == 'month' else 7
        predicted_daily = avg_revenue + (slope * (n + days_ahead/2))
        predicted_revenue = predicted_daily * days_ahead
        
        # Confidence interval (simplified)
        std_dev = math.sqrt(sum((r - avg_revenue) ** 2 for r in revenues) / len(revenues))
        margin_of_error = 1.96 * std_dev * math.sqrt(days_ahead)
        
        # Calculate R-squared
        ss_tot = sum((r - y_mean) ** 2 for r in revenues)
        ss_res = sum((revenues[i] - (avg_revenue + slope * (i - x_mean))) ** 2 for i in range(n))
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        forecast = RevenueForecast(
            coach_id=coach_id,
            forecast_date=forecast_date,
            forecast_period=forecast_period,
            predicted_revenue=max(0, predicted_revenue),
            revenue_lower_bound=max(0, predicted_revenue - margin_of_error),
            revenue_upper_bound=predicted_revenue + margin_of_error,
            confidence_level=0.95,
            model_type='linear_regression',
            model_accuracy=r_squared,
            training_period_days=90
        )
        
        db.session.add(forecast)
        db.session.commit()
        
        logger.info(f"Generated forecast for coach {coach_id}")
        return forecast


class CohortAnalysisService:
    """Service for cohort-based retention analysis"""
    
    @classmethod
    def create_cohort(
        cls,
        coach_id: int,
        name: str,
        period_start: date,
        period_end: date,
        cohort_type: str = 'acquisition'
    ) -> 'Cohort':
        """Create client cohort"""
        from app.models.reporting_cohort_models import Cohort
        from app.models.business_intelligence_models import ClientLifecycleMetric
        from app import db
        
        # Find clients in this period
        clients = ClientLifecycleMetric.query.filter_by(
            coach_id=coach_id
        ).filter(
            ClientLifecycleMetric.acquisition_date >= period_start,
            ClientLifecycleMetric.acquisition_date <= period_end
        ).all()
        
        total_clients = len(clients)
        active_clients = sum(1 for c in clients if c.is_active)
        churned_clients = total_clients - active_clients
        total_revenue = sum(c.total_revenue for c in clients)
        avg_revenue = total_revenue / total_clients if total_clients > 0 else 0
        
        cohort = Cohort(
            coach_id=coach_id,
            name=name,
            cohort_type=cohort_type,
            period_start=period_start,
            period_end=period_end,
            total_clients=total_clients,
            active_clients=active_clients,
            churned_clients=churned_clients,
            total_revenue=total_revenue,
            avg_revenue_per_client=avg_revenue
        )
        
        db.session.add(cohort)
        db.session.commit()
        
        # Calculate retention curve
        cls._calculate_retention_curve(cohort.id)
        
        return cohort
    
    @classmethod
    def _calculate_retention_curve(cls, cohort_id: int):
        """Calculate retention rates by period"""
        from app.models.reporting_cohort_models import Cohort
        from app.models.business_intelligence_models import ClientLifecycleMetric
        from app import db
        
        cohort = Cohort.query.get(cohort_id)
        if not cohort:
            return
        
        # Get cohort clients
        clients = ClientLifecycleMetric.query.filter_by(
            coach_id=cohort.coach_id
        ).filter(
            ClientLifecycleMetric.acquisition_date >= cohort.period_start,
            ClientLifecycleMetric.acquisition_date <= cohort.period_end
        ).all()
        
        # Calculate retention for each subsequent period (months)
        retention_data = {}
        
        for period in range(13):  # 12 months
            period_date = cohort.period_end + timedelta(days=30 * period)
            
            # Count active clients in this period
            active_in_period = sum(
                1 for c in clients
                if c.last_booking_date and c.last_booking_date >= period_date
            )
            
            retention_rate = (active_in_period / len(clients) * 100) if clients else 0
            
            retention_data[f"period_{period}"] = {
                'clients': active_in_period,
                'rate': round(retention_rate, 1)
            }
        
        cohort.retention_data = retention_data
        db.session.commit()
